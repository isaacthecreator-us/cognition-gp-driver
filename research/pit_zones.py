"""Find pit-lane zones from official practice telemetry.

The camera can follow the pit lane where it runs beside a straight. In telemetry that shows as an
off-track stretch at full speed (asphalt, not gravel) on a straight part of the lap, at the same
place every lap. Prints race-params entries: pit_lane_zones [[start_m, end_m, keep]] by distance
driven since the line (keep +1 = stay on the left edge), and lap_length_m.

    python -m research.pit_zones practice-telemetry.jsonl.gz [--track Spa]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

MARGIN_M = 15.0      # Zone margin before and after the excursion.
MIN_SPEED_MPS = 4.0  # Still fast while off track: a paved road, not gravel.


def read(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [r for r in map(json.loads, f) if r.get("type") == "tick"]


def find(rows: list[dict], track: str | None = None) -> dict:
    side_of = None
    if track:
        from simulation.grand_prix import time_trial
        from research.duel import TrackGeometry
        g = TrackGeometry(*time_trial.load_track_assets(track).centerline_widths.T)
        side_of = lambda r: g.project(r["x_m"], r["y_m"]).lateral_m  # noqa: E731
    laps, lap_start, odo, episodes, current = [], 0.0, 0.0, [], None
    for prev, r in zip(rows, rows[1:]):
        odo += max(0.0, r["observation"]["speed_mps"]) * 0.05
        if r["laps_completed"] > prev["laps_completed"]:
            laps.append(odo - lap_start)
            lap_start = odo
        lap_m = odo - lap_start
        if r["offtrack"] and r["speed_mps"] >= MIN_SPEED_MPS:
            if current is None:
                current = {"start": lap_m, "end": lap_m, "lat": [], "t": r["sim_time_s"]}
            current["end"] = lap_m
            if side_of:
                current["lat"].append(side_of(r))
        elif current is not None:
            episodes.append(current)
            current = None
    zones = []
    for e in episodes:
        keep = 0
        if e["lat"]:
            keep = 1 if sum(e["lat"]) / len(e["lat"]) < 0 else -1  # Went right -> keep left.
        zones.append({"t": e["t"], "zone": [round(e["start"] - MARGIN_M), round(e["end"] + MARGIN_M), keep]})
    return {"lap_length_m": round(sum(laps) / len(laps), 1) if laps else None, "excursions": zones}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("telemetry", type=Path)
    p.add_argument("--track")
    a = p.parse_args()
    print(json.dumps(find(read(a.telemetry), a.track), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
