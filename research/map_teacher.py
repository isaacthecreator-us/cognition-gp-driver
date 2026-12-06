"""A map-aware expert driver for the local simulator (training labels only).

It is never submitted: it reads the car's true pose, which a race driver does not
get. It follows the centreline with pure pursuit and a curvature speed profile.

    python -m research.map_teacher --track Spielberg --lat 6 --lookahead 1.2
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from simulation.grand_prix import pov, time_trial
from simulation.grand_prix.circuits import TRACKS_ROOT, track_name
from simulation.grand_prix.policy import Action

WHEELBASE_M = 0.3302  # f1tenth single-track default (lf + lr)
MAX_STEER = 0.4189
SPEED_CAP = 8.0

_POSE = {"x": 0.0, "y": 0.0, "yaw": 0.0}
_render = pov.PovCamera.render


def _render_and_record(self, x, y, theta):
    _POSE.update(x=float(x), y=float(y), yaw=float(theta))
    return _render(self, x, y, theta)


pov.PovCamera.render = _render_and_record


def current_pose() -> tuple[float, float, float]:
    return _POSE["x"], _POSE["y"], _POSE["yaw"]


def load_path(track: str, offset_frac: float = 0.0):
    name = track_name(track)
    c = np.loadtxt(TRACKS_ROOT / name / f"{name}_centerline.csv", delimiter=",")
    return c[:, :2].copy(), c[:, 2].copy(), c[:, 3].copy()


def curvature(xy: np.ndarray) -> np.ndarray:
    prev, nxt = np.roll(xy, 1, axis=0), np.roll(xy, -1, axis=0)
    a = np.linalg.norm(xy - prev, axis=1)
    b = np.linalg.norm(nxt - xy, axis=1)
    c = np.linalg.norm(nxt - prev, axis=1)
    cross = (xy[:, 0] - prev[:, 0]) * (nxt[:, 1] - prev[:, 1]) - (xy[:, 1] - prev[:, 1]) * (nxt[:, 0] - prev[:, 0])
    return 2 * np.abs(cross) / np.maximum(a * b * c, 1e-9)


def speed_profile(xy: np.ndarray, lat: float, brake: float, smooth: int = 5) -> np.ndarray:
    k = curvature(xy)
    if smooth > 1:
        kernel = np.ones(smooth) / smooth
        k = np.convolve(np.concatenate([k[-smooth:], k, k[:smooth]]), kernel, "same")[smooth:-smooth]
    v = np.minimum(SPEED_CAP, np.sqrt(lat / np.maximum(k, 1e-6)))
    ds = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    n = len(v)
    for _ in range(2):  # backward pass for braking, wrapping around the lap
        for i in range(2 * n - 1, -1, -1):
            j, nxt = i % n, (i + 1) % n
            v[j] = min(v[j], math.sqrt(v[nxt] ** 2 + 2 * brake * ds[j]))
    return v


class MapTeacher:
    def __init__(self, track: str, lat: float = 6.0, brake: float = 6.0, lookahead: float = 1.2,
                 lookahead_gain: float = 0.15, speed_scale: float = 1.0):
        self.xy, self.wl, self.wr = load_path(track)
        self.v = speed_profile(self.xy, lat, brake) * speed_scale
        self.lookahead, self.lookahead_gain = lookahead, lookahead_gain
        self.index = None

    def nearest(self, x: float, y: float) -> int:
        if self.index is None:
            d = np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y)
        else:
            idx = (self.index + np.arange(-20, 60)) % len(self.xy)
            d = np.full(len(self.xy), np.inf)
            d[idx] = np.hypot(self.xy[idx, 0] - x, self.xy[idx, 1] - y)
        self.index = int(np.argmin(d))
        return self.index

    def act(self, x: float, y: float, yaw: float, speed: float) -> Action:
        i = self.nearest(x, y)
        ld = self.lookahead + self.lookahead_gain * speed
        n = len(self.xy)
        j, dist = i, 0.0
        while dist < ld:
            k = (j + 1) % n
            dist += float(np.hypot(*(self.xy[k] - self.xy[j])))
            j = k
            if j == i:
                break
        dx, dy = self.xy[j] - (x, y)
        alpha = math.atan2(dy, dx) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        steer = math.atan2(2 * WHEELBASE_M * math.sin(alpha), max(ld, 1e-3))
        steer = float(np.clip(steer, -MAX_STEER, MAX_STEER))
        return Action(steer, float(self.v[i]))

    def __call__(self, observation) -> Action:
        x, y, yaw = current_pose()
        return self.act(x, y, yaw, float(observation.speed_mps))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--track", default="Spielberg")
    p.add_argument("--lat", type=float, default=6.0)
    p.add_argument("--brake", type=float, default=6.0)
    p.add_argument("--lookahead", type=float, default=1.2)
    p.add_argument("--lookahead-gain", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    teacher = MapTeacher(a.track, a.lat, a.brake, a.lookahead, a.lookahead_gain)
    config = time_trial.TimeTrialConfig(map_name=track_name(a.track), seed=a.seed, camera_seed=a.seed)
    result = time_trial.run_lap(teacher, config, cutoff_s=150.0)
    result.update(lat=a.lat, brake=a.brake, lookahead=a.lookahead)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
