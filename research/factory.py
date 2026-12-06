"""Model factory: benchmark race-params candidates against each other, safety first.

Each candidate is a set of overrides on top of a base ``race-params.json``. Every
candidate runs the same suite on the local simulator:

  * solo time-trial laps on every public track, forward and reversed
    (reversed laps stand in for a hidden track);
  * two-car duels (``research.duel``) against faster and slower rivals.

Score (lower is better) = total solo lap time + penalties:
  30 s per invalid solo lap or solo track-limit excursion,
  15 s per track-limit excursion of ours in a duel,
  60 s per collision or crash of ours in a duel.
Only a candidate with no penalties at all is *eligible* to become best.

After the seeds, each round mutates the best eligible candidates. Every job runs
in its own interpreter, because the planner keeps its limits in module globals.

    python -m research.factory run --out ~/factory --base race-params.json --rounds 6
    python -m research.factory job '<json spec>'      # one job; used internally
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ("Silverstone", "Spa", "Zandvoort", "Spielberg")

# Overridable knobs and their search ranges (max speed stays at the simulator's cap).
SEARCH_SPACE: dict[str, tuple[float, float]] = {
    "planner_lateral_accel": (11.0, 18.0),
    "planner_braking": (7.0, 12.0),
    "planner_reaction_s": (0.2, 0.32),
    "steer_lateral_limit": (5.0, 11.0),
    "steer_cap_min_rad": (0.03, 0.12),
    "pass_offset_m": (0.3, 0.55),
    "follow_braking_mps2": (4.5, 8.0),
    "behind_window_m": (3.0, 8.0),
    "squeeze_drop_mps": (0.3, 1.2),
}

SEEDS: list[tuple[str, dict]] = [
    ("baseline", {}),
    ("follow5", {"follow_braking_mps2": 5.0}),
    ("follow6", {"follow_braking_mps2": 6.0}),
    ("follow7", {"follow_braking_mps2": 7.0}),
    ("follow6_wide", {"follow_braking_mps2": 6.0, "behind_window_m": 7.0}),
    ("follow6_lat15", {"follow_braking_mps2": 6.0, "planner_lateral_accel": 15.0}),
    ("follow6_lat16", {"follow_braking_mps2": 6.0, "planner_lateral_accel": 16.0}),
    ("follow6_brk11", {"follow_braking_mps2": 6.0, "planner_braking": 11.0}),
]


def suite(laps: int = 3) -> list[dict]:
    jobs: list[dict] = []
    for track in TRACKS:
        jobs.append({"kind": "lap", "track": track, "reverse": False})
        jobs.append({"kind": "lap", "track": track, "reverse": True})
    for scenario in ("faster_behind", "faster_alongside", "slower_ahead", "slower_behind"):
        jobs.append({"kind": "duel", "track": "Spa", "scenario": scenario, "laps": laps, "seed": 0})
    jobs.append({"kind": "duel", "track": "Spa", "scenario": "faster_behind", "laps": laps, "seed": 1})
    jobs.append({"kind": "duel", "track": "Spa", "scenario": "erratic_ahead", "laps": laps, "seed": 0})
    for track in ("Silverstone", "Zandvoort", "Spielberg"):
        for scenario in ("faster_behind", "slower_ahead", "erratic_ahead"):
            jobs.append({"kind": "duel", "track": track, "scenario": scenario, "laps": laps, "seed": 0})
    return jobs


# ---------------------------------------------------------------- one job (child process)

def run_job(spec: dict) -> dict:
    sys.path.insert(0, str(ROOT))
    from simulation.grand_prix import time_trial
    import driver as driver_module

    drv = driver_module.Drive()
    drv.load(Path(spec["weights_dir"]))
    if spec["kind"] == "lap":
        if spec.get("reverse"):
            from research import reverse_lap
            time_trial.load_track_assets = reverse_lap._load_reversed
        config = time_trial.TimeTrialConfig(map_name=spec["track"], seed=spec.get("seed", 0),
                                            camera_seed=spec.get("seed", 0))
        r = time_trial.run_lap(drv.drive, config, cutoff_s=240.0)
        return {"valid": bool(r.get("valid")), "lap_time_s": r.get("lap_time_s"),
                "track_limits": int(r.get("track_limit_excursions") or 0), "reason": r.get("reason")}
    from research import duel
    r = duel.run_duel(drv.drive, spec["track"], duel.SCENARIOS[spec["scenario"]], laps=spec["laps"],
                      seed=spec.get("seed", 0), cutoff_s=100.0 * spec["laps"])
    return {"reason": r["reason"], "our_track_limits": r["our_track_limits"], "won": r["won"],
            "position_changes": r["position_changes"], "min_range_m": r["min_range_m"],
            "our_finish_s": r.get("our_finish_s"), "our_stopped_s": r.get("our_stopped_s", 0.0)}


def _child(spec: dict) -> dict:
    cmd = [sys.executable, "-m", "research.factory", "job", json.dumps(spec)]
    try:
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
        line = [l for l in out.stdout.splitlines() if l.startswith("{")][-1]
        return json.loads(line)
    except Exception as exc:  # noqa: BLE001 - a broken job is a penalty, not a crash.
        return {"error": repr(exc)[:200]}


# ---------------------------------------------------------------- scoring

def score(results: list[tuple[dict, dict]]) -> dict:
    pace, penalty, notes = 0.0, 0.0, []
    for spec, r in results:
        tag = f"{spec['track']}{'-rev' if spec.get('reverse') else ''}" + (f"/{spec['scenario']}" if spec["kind"] == "duel" else "")
        if "error" in r:
            penalty += 60; notes.append(f"{tag}: error"); continue
        if spec["kind"] == "lap":
            if r["valid"] and r["lap_time_s"]:
                pace += float(r["lap_time_s"])
            else:
                pace += 150.0; penalty += 30; notes.append(f"{tag}: invalid lap")
            if r["track_limits"]:
                penalty += 30 * r["track_limits"]; notes.append(f"{tag}: {r['track_limits']} track limits")
        else:
            if r["our_track_limits"]:
                penalty += 15 * r["our_track_limits"]; notes.append(f"{tag}: {r['our_track_limits']} track limits")
            if (r.get("our_stopped_s") or 0) > 5.0:  # 20 s below 0.25 m/s is a DNF.
                penalty += 60; notes.append(f"{tag}: stopped {r['our_stopped_s']} s")
            if r["reason"] in ("collision", "we_crashed"):
                penalty += 60; notes.append(f"{tag}: {r['reason']}")
    return {"pace_s": round(pace, 2), "penalty_s": penalty, "score": round(pace + penalty, 2),
            "eligible": penalty == 0, "notes": notes}


# ---------------------------------------------------------------- the loop

def mutate(params: dict, rng: random.Random) -> dict:
    child = dict(params)
    for key in rng.sample(sorted(SEARCH_SPACE), k=rng.choice((1, 2, 3))):
        lo, hi = SEARCH_SPACE[key]
        cur = float(child.get(key, (lo + hi) / 2))
        child[key] = round(min(hi, max(lo, cur + rng.gauss(0, 0.15 * (hi - lo)))), 3)
    return child


def evaluate(name: str, overrides: dict, base: dict, out: Path, pool: cf.Executor, laps: int) -> dict:
    cand = out / "candidates" / name
    cand.mkdir(parents=True, exist_ok=True)
    params = {**base, **overrides}
    (cand / "race-params.json").write_text(json.dumps(params, indent=1, sort_keys=True))
    jobs = [{**j, "weights_dir": str(cand)} for j in suite(laps)]
    t0 = time.time()
    results = list(zip(jobs, pool.map(_child, jobs)))
    entry = {"name": name, "overrides": overrides, **score(results), "wall_s": round(time.time() - t0),
             "results": [{**{k: v for k, v in s.items() if k != "weights_dir"}, **r} for s, r in results]}
    with open(out / "ledger.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def leaderboard(out: Path) -> list[dict]:
    rows = [json.loads(l) for l in (out / "ledger.jsonl").read_text().splitlines() if l.strip()]
    rows.sort(key=lambda e: (not e["eligible"], e["score"]))
    lines = ["# Model factory leaderboard", "",
             f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} - {len(rows)} candidates. "
             "Lower score is better; only candidates with no penalties are eligible.", "",
             "| # | Candidate | Eligible | Score | Solo pace (s) | Penalty (s) | Changes vs base | Problems |",
             "|---|---|---|---|---|---|---|---|"]
    for i, e in enumerate(rows, 1):
        ch = ", ".join(f"{k}={v}" for k, v in sorted(e["overrides"].items())) or "-"
        lines.append(f"| {i} | {e['name']} | {'yes' if e['eligible'] else 'no'} | {e['score']} | {e['pace_s']} | "
                     f"{e['penalty_s']} | {ch} | {'; '.join(e['notes'][:4]) or '-'} |")
    (out / "LEADERBOARD.md").write_text("\n".join(lines) + "\n")
    return rows


def run(out: Path, base_path: Path, rounds: int, per_round: int, workers: int, laps: int, seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    base = json.loads(base_path.read_text())
    rng = random.Random(seed)
    done = set()
    if (out / "ledger.jsonl").exists():
        done = {json.loads(l)["name"] for l in (out / "ledger.jsonl").read_text().splitlines() if l.strip()}
    with cf.ThreadPoolExecutor(workers) as pool:
        for name, ov in SEEDS:
            if name not in done:
                print(json.dumps({k: v for k, v in evaluate(name, ov, base, out, pool, laps).items() if k != "results"}), flush=True)
                leaderboard(out)
        for r in range(rounds):
            rows = leaderboard(out)
            parents = [e for e in rows if e["eligible"]][:3] or rows[:3]
            for i in range(per_round):
                parent = parents[i % len(parents)]
                name = f"r{len(done) + r}_{i}_{parent['name'][:12]}"
                ov = mutate(parent["overrides"], rng)
                print(json.dumps({k: v for k, v in evaluate(name, ov, base, out, pool, laps).items() if k != "results"}), flush=True)
                leaderboard(out)


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job"); j.add_argument("spec")
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--base", type=Path, required=True)
    r.add_argument("--rounds", type=int, default=6)
    r.add_argument("--per-round", type=int, default=4)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--laps", type=int, default=3)
    r.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "job":
        print(json.dumps(run_job(json.loads(a.spec))))
        return 0
    run(a.out, a.base, a.rounds, a.per_round, a.workers, a.laps, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
