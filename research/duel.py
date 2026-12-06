"""Local two-car duel: our camera driver against a map-aware opponent.

The public ``gp-sim`` only runs solo laps. This runs two cars in the same
f1tenth physics with the same camera and track-limit rules, and fills our
car's four radar slots from the true geometry. The opponent drives the
centreline with pure pursuit and steps aside to pass when it is close behind.

Radar conventions here: ``longitudinal_m`` > 0 ahead, ``lateral_m`` > 0 left,
``closing_speed_mps`` > 0 when the gap shrinks. The official race's signs are
not yet verified; see ``participants.racecraft`` *_SIGN constants.

    python -m research.duel --track Spielberg --scenario faster_behind --weights-dir W
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simulation.grand_prix import pov, time_trial
from simulation.grand_prix.circuits import track_name
from simulation.grand_prix.cli import load_driver
from simulation.grand_prix.policy import (
    Action, CarState, EMPTY_OPPONENTS, FrameHistory, Observation, OpponentReading, RaceSituation,
)
from simulation.grand_prix.race import TrackGeometry
from simulation.grand_prix.runoff import wheel_track_excesses

from .map_teacher import MapTeacher

CAR_LENGTH_M, CAR_WIDTH_M = 0.58, 0.31


@dataclass(frozen=True)
class Scenario:
    name: str
    gap_m: float          # Opponent start: metres along the track from us (+ ahead).
    lateral_m: float      # Opponent start offset from the centreline (+ left).
    our_lateral_m: float  # Our start offset.
    opponent_scale: float  # Opponent speed-profile multiplier.
    opponent_lat: float = 10.0
    description: str = ""
    erratic: bool = False  # Random sudden braking and weaving, like a struggling back-marker.
    stop_at_s: float = 0.0   # >0: at this time pull toward stop_side_m and stop for stop_for_s (a pit stop).
    stop_for_s: float = 0.0
    stop_side_m: float = 0.0


SCENARIOS = {
    s.name: s for s in (
        Scenario("faster_behind", -3.0, 0.0, 0.0, 1.0, description="Faster car starts 3 m behind: it should pass us cleanly."),
        Scenario("faster_alongside", 0.0, 0.45, -0.45, 1.0, description="Side by side at the start, faster car on our left."),
        Scenario("faster_ahead", 4.0, 0.0, 0.0, 1.0, description="Faster car starts 4 m ahead and pulls away; we follow."),
        Scenario("slower_ahead", 5.0, 0.0, 0.0, 0.65, description="Slower car 5 m ahead: we should catch and pass it."),
        Scenario("slower_behind", -3.0, 0.0, 0.0, 0.65, description="Slower car behind: we should pull away."),
        Scenario("pit_stop_ahead", 4.0, 0.0, 0.0, 1.0, stop_at_s=12.0, stop_for_s=8.0, stop_side_m=0.4,
                 description="Car ahead pulls to the side and stops for 8 s, then drives on: we must not stop with it."),
        Scenario("stall_ahead", 4.0, 0.0, 0.0, 1.0, stop_at_s=12.0, stop_for_s=8.0, stop_side_m=0.0,
                 description="Car ahead stops dead on the racing line for 8 s: we must go around it."),
        Scenario("erratic_ahead", 5.0, 0.0, 0.0, 0.65, erratic=True,
                 description="Slow back-marker ahead that brakes hard and weaves at random: we must not rear-end it."),
    )
}


def _project(geometry: TrackGeometry, x: float, y: float):
    return geometry.project(x, y)


class Opponent:
    """Map-aware rival. Moves to a passing line when it is right behind us."""

    def __init__(self, track: str, scenario: Scenario, geometry: TrackGeometry, seed: int = 0, dt: float = 0.05):
        self.teacher = MapTeacher(track, lat=scenario.opponent_lat, brake=6.0, speed_scale=scenario.opponent_scale)
        self.geometry = geometry
        self.base_xy = self.teacher.xy.copy()
        self.offset = 0.0
        self.erratic = scenario.erratic
        self.rng = np.random.default_rng(1000 + seed)
        self.dt = dt
        self.brake_left = 0.0    # Seconds left in a sudden slow-down.
        self.brake_to = 1.0      # Speed fraction during it.
        self.wander = 0.0        # Lateral offset it drifts towards.
        self.wander_left = 0.0
        self.scenario = scenario
        self.t = 0.0

    def _erratic(self) -> tuple[float, float]:
        """Return (speed fraction, lateral goal) for a back-marker that brakes and weaves at random."""
        if self.brake_left > 0:
            self.brake_left -= self.dt
        elif self.rng.random() < self.dt / 6.0:  # About one sudden slow-down every 6 s.
            self.brake_left = float(self.rng.uniform(0.5, 2.0))
            self.brake_to = float(self.rng.uniform(0.15, 0.6))
        self.wander_left -= self.dt
        if self.wander_left <= 0:
            self.wander = float(self.rng.uniform(-0.6, 0.6))
            self.wander_left = float(self.rng.uniform(1.0, 4.0))
        return (self.brake_to if self.brake_left > 0 else 1.0), self.wander

    def act(self, x, y, yaw, speed, rival_xy) -> Action:
        me = self.geometry.project(x, y)
        them = self.geometry.project(*rival_xy)
        gap = (them.s_m - me.s_m + self.geometry.length_m / 2) % self.geometry.length_m - self.geometry.length_m / 2
        want, frac = 0.0, 1.0
        self.t += self.dt
        sc = self.scenario
        if sc.stop_at_s > 0 and sc.stop_at_s - 1.5 <= self.t < sc.stop_at_s + sc.stop_for_s:
            want = sc.stop_side_m
            if self.t >= sc.stop_at_s:
                frac = 0.0
        elif self.erratic:
            frac, want = self._erratic()
        elif 0.0 < gap < 4.0:  # We are close behind the rival: pick the side away from it.
            want = -0.5 if them.lateral_m > 0 else 0.5
        self.offset += float(np.clip(want - self.offset, -0.03, 0.03))
        target = self.teacher.act(x - (-math.sin(yaw)) * self.offset, y - math.cos(yaw) * self.offset, yaw, speed)
        if frac < 1.0:
            target = Action(target.steering_rad, target.target_speed_mps * frac)
        if 0.0 < gap < 1.2 and abs(them.lateral_m - me.lateral_m) < CAR_WIDTH_M + 0.1:
            target = Action(target.steering_rad, min(target.target_speed_mps, max(0.0, speed - 1.0)))
        return target


def radar(me_xy, me_yaw, me_speed, them_xy, them_yaw, them_speed, geometry, me_s, them_s) -> OpponentReading:
    dx, dy = them_xy[0] - me_xy[0], them_xy[1] - me_xy[1]
    c, s = math.cos(me_yaw), math.sin(me_yaw)
    longitudinal = dx * c + dy * s
    lateral = -dx * s + dy * c
    rng = math.hypot(dx, dy)
    if rng > 25.0:
        return OpponentReading()
    rel_vx = them_speed * math.cos(them_yaw) - me_speed * c
    rel_vy = them_speed * math.sin(them_yaw) - me_speed * s
    closing = -(dx * rel_vx + dy * rel_vy) / max(rng, 1e-6)
    gap = (them_s - me_s + geometry.length_m / 2) % geometry.length_m - geometry.length_m / 2
    heading = (them_yaw - me_yaw + math.pi) % (2 * math.pi) - math.pi
    return OpponentReading(
        valid=True, range_m=rng, longitudinal_m=longitudinal, lateral_m=lateral,
        side=1 if lateral > 0 else -1, track_gap_m=gap, closing_speed_mps=closing,
        track_closing_speed_mps=(me_speed - them_speed) if gap > 0 else (them_speed - me_speed),
        relative_heading_rad=heading, length_m=CAR_LENGTH_M, width_m=CAR_WIDTH_M,
    )


def run_duel(driver, track: str, scenario: Scenario, *, laps: int = 2, seed: int = 0, cutoff_s: float = 200.0) -> dict:
    name = track_name(track)
    config = time_trial.TimeTrialConfig(map_name=name, seed=seed, camera_seed=seed)
    assets = time_trial.load_track_assets(name)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    texture, origin = pov.build_texture(geometry.xs, geometry.ys, geometry.w_left, geometry.w_right, seed=seed)
    camera = pov.PovCamera(texture, origin, width=config.image_width, height=config.image_height,
                           supersample=config.camera_supersample)
    import gymnasium as gym
    env = gym.make("f1tenth_gym:f1tenth-v0", config={
        "map": assets.track, "seed": seed, "num_agents": 2, "timestep": config.physics_timestep_s,
        "model": "st", "integrator": "rk4", "control_input": ["speed", "steering_angle"],
        "observation_config": {"type": "original"},
    })
    assets.runoff.install(env)
    start = time_trial.start_pose_from_centerline(assets.centerline_widths)[0]
    s0 = geometry.project(start[0], start[1]).s_m
    ours = geometry.point_at(s0, scenario.our_lateral_m)
    theirs = geometry.point_at(s0 + scenario.gap_m, scenario.lateral_m)
    opponent = Opponent(name, scenario, geometry, seed=seed,
                        dt=config.control_interval_steps() * config.physics_timestep_s)
    history = FrameHistory()
    interval = config.control_interval_steps()
    params = None
    traveled = [0.0, scenario.gap_m]
    prev_s = [geometry.project(*ours[:2]).s_m, geometry.project(*theirs[:2]).s_m]
    off = [False, False]
    excursions = [0, 0]
    min_range, events, overtakes = 1e9, [], 0
    stopped_s = 0.0  # Time we spent nearly stopped (< 0.5 m/s) after the first 3 s.
    order_prev = None
    reason, elapsed = "cutoff", 0.0
    finish = [None, None]
    try:
        state, _ = env.reset(seed=seed, options={"poses": np.array([ours, theirs])})
        params = env.unwrapped.sim.agents[0].params

        def project_wheel(x, y):
            p = geometry.project(x, y)
            return p.s_m, p.lateral_m

        for step in range(math.floor(cutoff_s / config.physics_timestep_s)):
            xs = [float(v) for v in state["poses_x"]]
            ys = [float(v) for v in state["poses_y"]]
            yaws = [float(v) for v in state["poses_theta"]]
            vs = [float(v) for v in state["linear_vels_x"]]
            if step % interval == 0:
                tick = step // interval
                frame = camera.render(xs[0], ys[0], yaws[0])
                s_now = [geometry.project(xs[i], ys[i]).s_m for i in range(2)]
                reading = radar((xs[0], ys[0]), yaws[0], vs[0], (xs[1], ys[1]), yaws[1], vs[1], geometry, s_now[0], s_now[1])
                position = 1 if traveled[0] >= traveled[1] else 2
                lap = int(traveled[0] // geometry.length_m) + 1
                situation = RaceSituation(position, min(lap, laps), laps,
                                          None if position == 1 else traveled[1] - traveled[0],
                                          None if position == 2 else traveled[0] - traveled[1],
                                          1.0, False, "not_required", False, True,
                                          compounds_used=("medium", "hard"), two_compound_satisfied=True)
                obs = Observation(frame, vs[0], tick, "race", previous_frame=history.advance(frame, tick),
                                  opponents=(reading,) + EMPTY_OPPONENTS[1:], situation=situation,
                                  car_state=CarState(track_limit_strikes=excursions[0]))
                a = driver(obs)
                if vs[0] < 0.5 and tick * interval * config.physics_timestep_s > 3.0:
                    stopped_s += interval * config.physics_timestep_s
                b = opponent.act(xs[1], ys[1], yaws[1], vs[1], (xs[0], ys[0]))
                control = np.array([[a.steering_rad, min(a.target_speed_mps, 8.0)],
                                    [b.steering_rad, min(b.target_speed_mps, 8.0)]])
                if reading.valid:
                    min_range = min(min_range, reading.range_m)
            state, _, terminated, truncated, _ = env.step(control)
            elapsed = (step + 1) * config.physics_timestep_s
            hit = [bool(c) for c in state["collisions"]]
            if any(hit):
                apart = math.hypot(float(state["poses_x"][0]) - float(state["poses_x"][1]),
                                   float(state["poses_y"][0]) - float(state["poses_y"][1]))
                if apart < 1.0:
                    reason = "collision"          # Car-to-car contact.
                elif hit[0]:
                    reason = "we_crashed"         # Into a barrier, on our own.
                else:
                    reason = "rival_crashed"
                events.append({"t": round(elapsed, 2), "event": reason, "apart_m": round(apart, 2)})
                break
            for i in range(2):
                x, y, yaw = (float(state[k][i]) for k in ("poses_x", "poses_y", "poses_theta"))
                s_new = geometry.project(x, y).s_m
                L = geometry.length_m
                traveled[i] += (s_new - prev_s[i] + L / 2) % L - L / 2
                prev_s[i] = s_new
                outside = max(wheel_track_excesses(x, y, yaw, project_wheel, geometry.width_at, params)) > 1e-12
                if outside and not off[i]:
                    excursions[i] += 1
                    events.append({"t": round(elapsed, 2), "event": "track_limits", "car": "us" if i == 0 else "rival"})
                off[i] = outside
                if finish[i] is None and traveled[i] >= laps * geometry.length_m:
                    finish[i] = round(elapsed, 2)
            order = traveled[0] > traveled[1]
            if order_prev is not None and order != order_prev:
                overtakes += 1
                events.append({"t": round(elapsed, 2), "event": "we_pass" if order else "rival_passes"})
            order_prev = order
            if finish[0] is not None and (finish[1] is not None or elapsed > finish[0] + 5):
                reason = "finished"
                break
            if finish[0] is None and finish[1] is not None and elapsed > finish[1] + 60:
                reason = "we_did_not_finish"
                break
    finally:
        env.close()
    return {
        "track": name, "scenario": scenario.name, "reason": reason,
        "our_finish_s": finish[0], "rival_finish_s": finish[1],
        "won": finish[0] is not None and (finish[1] is None or finish[0] <= finish[1]),
        "our_track_limits": excursions[0], "rival_track_limits": excursions[1],
        "min_range_m": round(min_range, 2), "our_stopped_s": round(stopped_s, 2), "position_changes": overtakes, "events": events[:20],
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--track", default="Spielberg", type=str.title)
    p.add_argument("--scenario", default="faster_behind", choices=sorted(SCENARIOS))
    p.add_argument("--policy", type=Path, default=Path("."))
    p.add_argument("--entry-point", default="driver:Drive")
    p.add_argument("--weights-dir", type=Path)
    p.add_argument("--laps", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    driver = load_driver(a.policy.resolve(), a.entry_point, a.weights_dir.resolve() if a.weights_dir else None)
    print(json.dumps(run_duel(driver, a.track, SCENARIOS[a.scenario], laps=a.laps, seed=a.seed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
