"""Run one time trial in the public simulator and turn its output into a RunResult.

Uses ``gp-sim lap`` from https://github.com/Zakee47/cognition-grand-prix-sim
(``pip install git+https://github.com/Zakee47/cognition-grand-prix-sim.git``).
The command runs from the starter checkout with ``--policy .``, stops at the
first completed lap, collision or cutoff, prints one JSON summary on stdout
(``lap_time_s``, ``valid``, ``track_limit_excursions``, ``reason``, ...) and
exits non-zero unless the lap is valid.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from .experiments import RunResult

TRACKS = ("Spielberg", "Silverstone", "Spa", "Zandvoort")


def time_trial_command(track: str, weights: Path | None, *, gp_sim: str = "gp-sim",
                       entry_point: str = "driver:Drive", seed: int | None = None,
                       cutoff_s: float | None = None, extra: list[str] | None = None) -> list[str]:
    """``gp-sim lap`` for the policy in the working directory (run it with ``cwd=starter``)."""
    track = track.title()
    if track not in TRACKS:
        raise ValueError(f"unknown track {track!r}; expected one of {', '.join(TRACKS)}")
    cmd = [gp_sim, "lap", "--track", track, "--policy", "."]
    if entry_point != "driver:Drive":
        cmd += ["--entry-point", entry_point]
    if weights is not None:
        cmd += ["--weights-dir", str(weights)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if cutoff_s is not None:
        cmd += ["--cutoff", str(cutoff_s)]
    return cmd + list(extra or [])


def parse_result(payload: dict[str, Any], *, candidate_id: str, track: str, run: int,
                 sim_seconds: float = 0.0) -> RunResult:
    valid = payload.get("valid") is True
    lap = payload.get("lap_time_s")
    lap_time = float(lap) if valid and isinstance(lap, (int, float)) and lap > 0 else None
    reason = str(payload.get("reason") or ("completed" if valid else "invalid"))
    return RunResult(
        candidate_id=candidate_id, track=track, run=run, valid_laps=1 if lap_time is not None else 0,
        lap_time_s=lap_time, collision=reason == "collision",
        off_track=int(payload.get("track_limit_excursions", 0) or 0),
        status=reason, sim_seconds=sim_seconds,
    )


def _last_json_line(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
    return None


def run_time_trial(*, starter: Path, weights: Path | None, track: str, candidate_id: str, run: int,
                   workdir: Path, timeout_s: float = 900.0, gp_sim: str = "gp-sim", seed: int | None = None,
                   extra: list[str] | None = None, entry_point: str = "driver:Drive") -> RunResult:
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / f"{track}-{run}.json"
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    cmd = time_trial_command(track, weights, gp_sim=gp_sim, entry_point=entry_point,
                             seed=run if seed is None else seed, extra=extra)
    started = time.time()
    try:
        proc = subprocess.run(cmd, cwd=starter, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return RunResult(candidate_id, track, run, status="timeout", error=f"over {timeout_s:.0f}s")
    except FileNotFoundError as error:
        return RunResult(candidate_id, track, run, status="crashed", error=str(error))
    elapsed = time.time() - started
    payload = _last_json_line(proc.stdout or "")
    if payload is None:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        return RunResult(candidate_id, track, run, status="crashed", error=tail, sim_seconds=elapsed)
    out.write_text(json.dumps(payload, indent=1, sort_keys=True))
    return parse_result(payload, candidate_id=candidate_id, track=track, run=run, sim_seconds=elapsed)
