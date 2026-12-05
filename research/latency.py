"""Measure the driver's per-action compute latency, as the worker would call it.

Run in its own process so the policy import is isolated:

    python -m research.latency --source . --weights path/to/weights [--n 300]

Feeds full-size frames with history and four valid radar slots (the slowest
realistic case) and prints JSON with p50/p95/max in milliseconds. This excludes
transport and frame decoding, which the 50 ms race deadline also covers, so
keep a wide margin (the loop gates on 25 ms by default).
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np


def measure(source: Path, weights: Path, n: int = 300, warmup: int = 20) -> dict[str, float]:
    sys.path.insert(0, str(source))
    from simulation.grand_prix.policy import Observation, OpponentReading

    module = importlib.import_module("driver")
    drive = module.Drive() if isinstance(module.Drive, type) else module.Drive
    drive.load(weights)
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(4, 240, 320, 3), dtype=np.uint8)
    radar = tuple(OpponentReading(valid=True, range_m=3.0 + i, longitudinal_m=3.0 + i, lateral_m=0.2 * i,
                                  closing_speed_mps=0.5) for i in range(4))
    times = []
    for i in range(warmup + n):
        obs = Observation(frames[i % 4], 6.0, i, "race", previous_frame=frames[(i - 1) % 4], opponents=radar)
        start = time.perf_counter()
        drive.drive(obs)
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    arr = np.asarray(times)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(arr.max()), "n": n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()
    print(json.dumps(measure(args.source, args.weights, args.n)))


if __name__ == "__main__":
    main()
