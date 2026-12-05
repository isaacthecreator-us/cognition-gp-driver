"""Tests for the research loop logic. Run: python -m unittest research.test_research"""

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from research.experiments import (
    ALL_TRACKS, DEFAULT_RECIPE, HOLDOUT_TRACK, Candidate, Latency, Ledger, RunResult, data_key, fitness,
    mutate, race_params, random_proposals, recipe_id, validate_recipe,
)
from research.researcher import build_messages, parse_reply, propose
from research.sim_runner import parse_result, time_trial_command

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
    def test_parses_documented_fields_and_nested_lap_times(self):
        payload = {"status": "classified", "valid_laps": 1, "collision": False,
                   "termination_reason": "cutoff", "laps": [{"lap_time_s": 71.2}, {"lap_time_s": 69.8}]}
        r = parse_result(payload, candidate_id="a", track="Spa", run=0)
        self.assertTrue(r.valid)
        self.assertEqual(r.lap_time_s, 69.8)
        dnf = parse_result({"status": "dnf", "valid_laps": 0, "lap_time_s": 50}, candidate_id="a",
                           track="Spa", run=0)
        self.assertFalse(dnf.valid)

    def test_command_matches_practice_docs(self):
        cmd = time_trial_command("py", "Spa", Path("/s"), None, Path("/o.json"),
                                 entry_point="participants.cv_planner:Driver")
        self.assertEqual(cmd[:5], ["xvfb-run", "-a", "py", "-m", "simulation.grand_prix.time_trial"])
        self.assertIn("participants.cv_planner:Driver", cmd)
        self.assertNotIn("--weights-dir", cmd)


if __name__ == "__main__":
    unittest.main()
