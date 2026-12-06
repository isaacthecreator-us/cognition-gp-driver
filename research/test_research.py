"""Tests for the research loop logic. Run: python -m unittest research.test_research"""

import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.experiments import (
    ALL_TRACKS, DEFAULT_RECIPE, HOLDOUT_TRACK, Candidate, Latency, Ledger, RunResult, data_key, fitness,
    mutate, race_params, random_proposals, recipe_id, validate_recipe,
)
from research.researcher import build_messages, parse_reply, propose
from research.sim_runner import parse_result, run_time_trial, time_trial_command

FAST = Latency(3.0, 5.0, 9.0)


def runs(cid, times, holdout_valid=True, n=2):
    out = []
    for track, t in zip(ALL_TRACKS, times):
        for i in range(n):
            ok = holdout_valid or track != HOLDOUT_TRACK
            out.append(RunResult(cid, track, i, valid_laps=1 if ok else 0, lap_time_s=t if ok else None))
    return out


class RecipeTest(unittest.TestCase):
    def test_validate_fills_defaults_clamps_and_rejects(self):
        r = validate_recipe({"epochs": 999, "speed_scale": 0.1})
        self.assertEqual((r["epochs"], r["speed_scale"], r["batch_size"]), (80, 0.7, 32))
        for bad in ({"lr": 1}, {"batch_size": 33}, {"speed_scale": float("nan")}):
            with self.assertRaises(ValueError):
                validate_recipe(bad)

    def test_ids_are_stable_and_data_key_ignores_training_knobs(self):
        self.assertEqual(recipe_id({}), recipe_id(DEFAULT_RECIPE))
        a, b = dict(DEFAULT_RECIPE), {**DEFAULT_RECIPE, "epochs": 50, "speed_scale": 1.2}
        self.assertNotEqual(recipe_id(a), recipe_id(b))
        self.assertEqual(data_key(a, "Spa"), data_key(b, "Spa"))
        self.assertEqual(race_params(b), {"speed_scale": 1.2, "speed_cap_mps": 0.0})

    def test_mutation_stays_in_space(self):
        rng = random.Random(1)
        for _ in range(200):
            validate_recipe(mutate(DEFAULT_RECIPE, rng, strength=2.0))


class FitnessTest(unittest.TestCase):
    def test_score_sums_track_means_and_penalises_invalid_runs(self):
        f = fitness(runs("a", [60, 100, 90, 70]), FAST)
        self.assertTrue(f.gated)
        self.assertEqual(f.score, 320)
        g = fitness(runs("a", [60, 100, 90, 70])[:-1] + [RunResult("a", HOLDOUT_TRACK, 1)], FAST)
        self.assertEqual(g.per_track[HOLDOUT_TRACK], (70 + 160) / 2)
        self.assertTrue(g.gated)  # 50% held-out valid meets the default gate.

    def test_gates_on_holdout_and_latency(self):
        self.assertFalse(fitness(runs("a", [60, 100, 90, 70], holdout_valid=False), FAST).gated)
        slow = fitness(runs("a", [60, 100, 90, 70]), Latency(10, 40, 60))
        self.assertFalse(slow.gated)
        self.assertIn("p95 latency", slow.reasons[0])
        self.assertFalse(fitness(runs("a", [60, 100, 90, 70]), None).gated)


class LedgerTest(unittest.TestCase):
    def test_leaderboard_best_and_rounds(self):
        with TemporaryDirectory() as d:
            ledger = Ledger(Path(d))
            fast, slow, broken = (Candidate({"epochs": e}, round=0) for e in (30, 10, 50))
            for c, times, ok in ((fast, [50, 80, 70, 60], True), (slow, [60, 90, 80, 70], True),
                                 (broken, [40, 70, 60, 50], False)):
                ledger.add_candidate(c)
                ledger.add_fitness(c.id, fitness(runs(c.id, times, holdout_valid=ok), FAST))
            self.assertEqual(ledger.best()["candidate_id"], fast.id)  # Broken one is faster but gated out.
            self.assertEqual([r["candidate_id"] for r in ledger.leaderboard()], [fast.id, slow.id, broken.id])
            self.assertEqual(ledger.next_round(), 1)
            props = random_proposals(ledger, 5, random.Random(0), 1)
            self.assertEqual(len(props), 5)
            self.assertTrue(all(p.parent == fast.id and p.id not in ledger.seen() for p in props))

    def test_first_round_starts_with_the_baseline(self):
        with TemporaryDirectory() as d:
            props = random_proposals(Ledger(Path(d)), 3, random.Random(0), 0)
            self.assertEqual(props[0].id, recipe_id(DEFAULT_RECIPE))


class ResearcherTest(unittest.TestCase):
    def test_llm_proposals_are_validated_deduped_and_topped_up(self):
        reply = "Here you go:\n```json\n" + json.dumps({"analysis": "More epochs should help.", "proposals": [
            {"recipe": {"epochs": 40}, "rationale": "longer training"},
            {"recipe": {"epochs": 40}, "rationale": "duplicate"},
            {"recipe": {"learning_rate": 1}, "rationale": "not in the space"},
        ]}) + "\n```"
        with TemporaryDirectory() as d:
            ledger = Ledger(Path(d))
            seen = []
            cands, analysis = propose(ledger, 3, 0, chat=lambda m: seen.append(m) or reply)
        self.assertEqual(len(cands), 3)
        self.assertEqual((cands[0].proposer, cands[0].recipe["epochs"]), ("llm", 40))
        self.assertTrue(all(c.proposer == "random" for c in cands[1:]))
        self.assertIn("More epochs", analysis)
        self.assertIn("dropped invalid proposal", analysis)
        self.assertIn("speed_scale", seen[0][0]["content"])

    def test_broken_llm_falls_back_to_random_search(self):
        with TemporaryDirectory() as d:
            cands, analysis = propose(Ledger(Path(d)), 2, 0, chat=lambda m: "sorry, no JSON")
        self.assertEqual(len(cands), 2)
        self.assertIn("random search", analysis)

    def test_prompt_carries_leaderboard(self):
        with TemporaryDirectory() as d:
            ledger = Ledger(Path(d))
            c = Candidate({"epochs": 33}, "try it")
            ledger.add_candidate(c)
            ledger.add_fitness(c.id, fitness(runs(c.id, [50, 80, 70, 60]), FAST))
            payload = json.loads(build_messages(ledger, 2)[1]["content"])
        self.assertEqual(payload["best_so_far"][0]["recipe"]["epochs"], 33)
        self.assertEqual(parse_reply('{"proposals": []}'), ("", []))


class SimRunnerTest(unittest.TestCase):
    def test_parses_gp_sim_lap_summary(self):
        payload = {"track": "Spa", "valid": True, "reason": "completed", "laps": 1, "lap_time_s": 69.8,
                   "sim_time_s": 69.8, "track_limit_excursions": 0}
        r = parse_result(payload, candidate_id="a", track="Spa", run=0)
        self.assertTrue(r.valid)
        self.assertEqual((r.lap_time_s, r.status, r.off_track), (69.8, "completed", 0))
        strikes = parse_result({"valid": False, "reason": "track_limits", "laps": 1, "lap_time_s": 50.0,
                                "track_limit_excursions": 3}, candidate_id="a", track="Spa", run=0)
        self.assertFalse(strikes.valid)
        self.assertEqual((strikes.lap_time_s, strikes.off_track), (None, 3))
        crash = parse_result({"valid": False, "reason": "collision", "lap_time_s": None},
                             candidate_id="a", track="Spa", run=0)
        self.assertTrue(crash.collision)
        self.assertFalse(crash.valid)

    def test_command_matches_gp_sim_cli(self):
        cmd = time_trial_command("Spa", Path("/w"))
        self.assertEqual(cmd, ["gp-sim", "lap", "--track", "Spa", "--policy", ".", "--weights-dir", "/w"])
        cv = time_trial_command("Zandvoort", None, entry_point="participants.cv_planner:Driver", seed=3)
        self.assertIn("participants.cv_planner:Driver", cv)
        self.assertEqual(cv[cv.index("--seed") + 1], "3")
        self.assertNotIn("--weights-dir", cv)
        self.assertEqual(time_trial_command("spielberg", None)[3], "Spielberg")
        with self.assertRaises(ValueError):
            time_trial_command("Monza", None)

    def test_run_time_trial_reads_stdout_json(self):
        summary = {"valid": False, "reason": "track_limits", "lap_time_s": 80.0, "track_limit_excursions": 2}
        done = subprocess.CompletedProcess([], 1, stdout="loading\n" + json.dumps(summary) + "\n", stderr="")
        with TemporaryDirectory() as d, patch("research.sim_runner.subprocess.run", return_value=done) as run:
            r = run_time_trial(starter=Path(d), weights=None, track="Spa", candidate_id="a", run=1,
                               workdir=Path(d) / "tt")
            saved = json.loads((Path(d) / "tt" / "Spa-1.json").read_text())
        self.assertEqual(run.call_args.kwargs["cwd"], Path(d))
        self.assertEqual(run.call_args.args[0][:6], ["gp-sim", "lap", "--track", "Spa", "--policy", "."])
        self.assertEqual((r.status, r.off_track, r.valid), ("track_limits", 2, False))
        self.assertEqual(saved, summary)
        failed = subprocess.CompletedProcess([], 2, stdout="", stderr="cannot load policy")
        with TemporaryDirectory() as d, patch("research.sim_runner.subprocess.run", return_value=failed):
            r = run_time_trial(starter=Path(d), weights=None, track="Spa", candidate_id="a", run=0,
                               workdir=Path(d))
        self.assertEqual(r.status, "crashed")
        self.assertIn("cannot load policy", r.error)


if __name__ == "__main__":
    unittest.main()


def test_factory_scoring_puts_safety_first():
    from research import factory
    lap = {"kind": "lap", "track": "Spa"}
    duel = {"kind": "duel", "track": "Spa", "scenario": "faster_behind"}
    clean = factory.score([(lap, {"valid": True, "lap_time_s": 85.0, "track_limits": 0}),
                           (duel, {"reason": "finished", "our_track_limits": 0})])
    crash = factory.score([(lap, {"valid": True, "lap_time_s": 80.0, "track_limits": 0}),
                           (duel, {"reason": "collision", "our_track_limits": 0})])
    assert clean["eligible"] and not crash["eligible"]
    assert clean["score"] < crash["score"]


def test_factory_mutations_stay_in_range():
    import random
    from research import factory
    rng = random.Random(1)
    for _ in range(200):
        child = factory.mutate({"follow_braking_mps2": 6.0}, rng)
        for key, value in child.items():
            lo, hi = factory.SEARCH_SPACE[key]
            assert lo <= value <= hi
