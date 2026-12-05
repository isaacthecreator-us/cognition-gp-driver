"""Run one time trial in the scoring simulator and turn its output into a RunResult.

Uses the command from PRACTICE.md ("Public Spielberg practice"). The result JSON
schema is only partly documented (status, valid_laps, collision,
termination_reason); ``parse_result`` reads those and searches for lap times
defensively. Confirm the field names against the scoring checkout and tighten
``LAP_TIME_KEYS`` once it is available.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from .experiments import RunResult

LAP_TIME_KEYS = ("best_lap_s", "best_lap_time_s", "lap_time_s", "best_lap_time", "lap_times_s", "lap_times")


def time_trial_command(python: str, track: str, starter: Path, weights: Path | None, out: Path,
                       telemetry: Path | None = None, extra: list[str] | None = None,
                       entry_point: str = "driver:Drive") -> list[str]:
    cmd = ["xvfb-run", "-a", python, "-m", "simulation.grand_prix.time_trial", "practice",
           "--map", track, "--policy-cwd", str(starter), "--entry-point", entry_point, "--out", str(out)]
    if weights is not None:
        cmd += ["--weights-dir", str(weights)]
    if telemetry is not None:
        cmd += ["--telemetry-dir", str(telemetry)]
    return cmd + list(extra or [])


def _lap_times(payload: Any) -> list[float]:
    """Find lap times anywhere in the result JSON under the known key names."""
    found: list[float] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in LAP_TIME_KEYS:
                values = value if isinstance(value, list) else [value]
                found += [float(v) for v in values if isinstance(v, (int, float)) and v > 0]
            elif isinstance(value, (dict, list)):
                found += _lap_times(value)
    elif isinstance(payload, list):
        for item in payload:
            found += _lap_times(item)
    return found


def parse_result(payload: dict[str, Any], *, candidate_id: str, track: str, run: int,
                 sim_seconds: float = 0.0) -> RunResult:
    valid_laps = int(payload.get("valid_laps", 0) or 0)
    laps = _lap_times(payload)
    return RunResult(
        candidate_id=candidate_id, track=track, run=run, valid_laps=valid_laps,
        lap_time_s=min(laps) if (laps and valid_laps > 0) else None,
        collision=bool(payload.get("collision", False)),
        off_track=int(payload.get("off_track_events", payload.get("track_limit_strikes", 0)) or 0),
        status=str(payload.get("status", "unknown")), sim_seconds=sim_seconds,
    )


def run_time_trial(*, scoring: Path, python: str, starter: Path, weights: Path | None, track: str,
                   candidate_id: str, run: int, workdir: Path, timeout_s: float = 900.0,
                   extra: list[str] | None = None, entry_point: str = "driver:Drive") -> RunResult:
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / f"{track}-{run}.json"
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    started = time.time()
    try:
        proc = subprocess.run(time_trial_command(python, track, starter, weights, out, extra=extra,
                                                  entry_point=entry_point),
                              cwd=scoring, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return RunResult(candidate_id, track, run, status="timeout", error=f"over {timeout_s:.0f}s")
    elapsed = time.time() - started
    if not out.exists():
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        return RunResult(candidate_id, track, run, status="crashed", error=tail, sim_seconds=elapsed)
    return parse_result(json.loads(out.read_text()), candidate_id=candidate_id, track=track, run=run,
                        sim_seconds=elapsed)
