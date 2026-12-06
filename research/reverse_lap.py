"""Drive a bundled circuit backwards: an unseen-corners check for the hidden rounds.

The reversed lap starts at the same point facing the other way, with left and
right track widths swapped. Lap timing, track limits and the camera are the
simulator's own; only the direction changes. Local practice only.

    python -m research.reverse_lap --track Spa --weights-dir WEIGHTS [--seed N]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from simulation.grand_prix import time_trial
from simulation.grand_prix.circuits import track_name
from simulation.grand_prix.cli import load_driver
from simulation.grand_prix.runoff import RunoffMap

_load = time_trial.load_track_assets


def reversed_centerline(centerline: np.ndarray) -> np.ndarray:
    """Same loop, opposite direction: keep the start point, swap left and right widths."""
    flipped = np.vstack([centerline[:1], centerline[:0:-1]])
    return flipped[:, [0, 1, 3, 2]].copy()


def _load_reversed(map_name, map_dir=None):
    assets = _load(map_name, map_dir)
    centerline = reversed_centerline(assets.centerline_widths)
    name = track_name(map_name)
    runoff = RunoffMap(centerline, time_trial.TRACKS_ROOT / name / f"{name}_runoff.json")
    runoff.rasterize(assets.track)
    return replace(assets, centerline_widths=centerline, runoff=runoff)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--track", required=True, type=str.title)
    p.add_argument("--policy", type=Path, default=Path("."))
    p.add_argument("--entry-point", default="driver:Drive")
    p.add_argument("--weights-dir", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cutoff", type=float, default=240.0)
    a = p.parse_args()
    time_trial.load_track_assets = _load_reversed
    driver = load_driver(a.policy.resolve(), a.entry_point, a.weights_dir.resolve() if a.weights_dir else None)
    config = time_trial.TimeTrialConfig(map_name=track_name(a.track), seed=a.seed, camera_seed=a.seed)
    result = time_trial.run_lap(driver, config, cutoff_s=a.cutoff)
    result["direction"] = "reverse"
    print(json.dumps(result, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
