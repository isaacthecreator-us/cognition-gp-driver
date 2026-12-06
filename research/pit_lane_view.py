"""Paint a pit lane beside a straight into the local camera texture.

Official Spa practice (GP3): where the pit lane runs alongside the main straight, the camera saw
one wide grey road and the car drifted ~2.3 m into the pit lane every lap (a track-limit strike).
The local simulator has no pit lane, so this patch recreates the view for testing. Physics are
unchanged: driving there is simply off track, so the lap shows a track-limit excursion.

    python -m research.pit_lane_view Spa --weights DIR        # one lap with the pit lane painted
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# Track name -> (start s, end s, inner lateral, outer lateral) in metres; + is left of travel.
PIT_LANES = {"Spa": (150.0, 180.0, -0.6, -2.8)}


def _arc(xs, ys):
    return np.r_[0.0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]


def paint(texture, origin, xs, ys, lane, taper_m=6.0):
    x0, y0, res = origin
    s = _arc(xs, ys)
    start, end, inner, outer = lane
    dx, dy = np.gradient(xs), np.gradient(ys)
    n = np.hypot(dx, dy)
    nx, ny = -dy / n, dx / n  # Unit normal to the left.
    poly_in, poly_out = [], []
    for i in np.flatnonzero((s >= start - taper_m) & (s <= end + taper_m)):
        k = min(1.0, (s[i] - (start - taper_m)) / taper_m, ((end + taper_m) - s[i]) / taper_m)
        k = max(0.0, k)
        lat_out = inner + k * (outer - inner)
        poly_in.append(((xs[i] + nx[i] * inner - x0) / res, (ys[i] + ny[i] * inner - y0) / res))
        poly_out.append(((xs[i] + nx[i] * lat_out - x0) / res, (ys[i] + ny[i] * lat_out - y0) / res))
    poly = np.array(poly_in + poly_out[::-1], np.int32)
    cv2.fillPoly(texture, [poly], (72, 72, 78))
    return texture


def install(track: str) -> None:
    from simulation.grand_prix import pov

    if getattr(pov.build_texture, "_pit_lane", False):
        return
    original = pov.build_texture

    def build_texture(xs, ys, w_left, w_right, *args, **kwargs):
        texture, origin = original(xs, ys, w_left, w_right, *args, **kwargs)
        lane = PIT_LANES.get(track)
        return (paint(texture, origin, np.asarray(xs), np.asarray(ys), lane) if lane else texture), origin

    build_texture._pit_lane = True
    pov.build_texture = build_texture


def run(track: str, weights: Path, seed: int = 0) -> dict:
    install(track)
    from simulation.grand_prix import time_trial
    import driver as driver_module

    drv = driver_module.Drive()
    drv.load(weights)
    r = time_trial.run_lap(drv.drive, time_trial.TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed),
                           cutoff_s=240.0)
    return {"track": track, "valid": bool(r.get("valid")), "lap_time_s": r.get("lap_time_s"),
            "track_limits": int(r.get("track_limit_excursions") or 0), "reason": r.get("reason")}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("track")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print(json.dumps(run(a.track, a.weights, a.seed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
