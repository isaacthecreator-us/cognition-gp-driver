"""Official entry: base vision policy + race-craft rules + guaranteed pit strategy.

Optional tuning files in the staged weights directory (read at ``load``):
  race-params.json      -> RaceCraftParams overrides
  strategy-params.json  -> StrategyParams overrides
These let the research loop ship tuned rules with the weights, no code change.
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.ma  # noqa: F401 - np.median/np.percentile import it lazily on first use.

from simulation.grand_prix.policy import Action, Observation

from . import cv_planner as cv_planner_module
from .cv_planner import Driver as CVPlanner
from .racecraft import BUSY_PIT_STATES, RaceCraft, RaceCraftParams
from .strategy import PitPlanner, StrategyParams
from .tyre_strategy import choose_starting_tyre as default_starting_tyre
from .worker_policy import Driver as BaseDriver

RACE_PARAMS_FILE = "race-params.json"
STRATEGY_PARAMS_FILE = "strategy-params.json"
# Learned checkpoints the starter worker can load. If none is staged, drive with
# the weight-free camera planner instead.
LEARNED_CHECKPOINTS = ("grand-prix.weights.npz", "rookie.weights.npz", "track.weights.npz", "toy.weights.json")


UNSTICK_SPEED_MPS = 1.5
# Stall watchdog. A car below 0.25 m/s for 20 s is retired (DNF). Once we have moved at all,
# never sit below STALL_SPEED_MPS for more than STALL_TICKS (20 Hz) outside our own pit stop.
CONTROL_DT_S = 0.05      # 20 Hz control ticks.
STALL_SPEED_MPS = 0.4
STALL_TICKS = 20          # 1 s.
STALL_PUSH_MPS = 8.0      # From standstill the sim's throttle is ~1.2 m/s² per m/s of target speed:
                          # gravel holds 3.8 m/s², so a gentle push never gets out. Ask for full speed.
RECOVER_MPS = 2.0         # After a stall, keep at least this pace for RECOVER_TICKS back to the road.
RECOVER_BLIND_MPS = 3.0   # ...and this when the camera sees no road (gravel drag is ~3.8 + 0.55 v m/s²).
RECOVER_TICKS = 60
BLIND_STEER_RAD = 0.4     # No road in view: circle toward the side the road was last seen.
STALL_WIGGLE_TICKS = 60
# Five track-limit / wall strikes is a black flag (GP1 was lost this way). From two strikes on,
# corner slower and pass less wide: (corner grip factor, line-offset factor) by strike count.
STRIKE_CAUTION = {0: (1.0, 1.0), 1: (1.0, 1.0), 2: (0.94, 0.9), 3: (0.88, 0.8), 4: (0.8, 0.65)}   # Still stuck after a further 3 s: sweep the steering to slide off.
UNSTICK_GAIN = 0.35
WHEELBASE_M = 0.33
MIN_CORNER_SPEED_MPS = 1.5


def road_heading(frame) -> float | None:
    """Steering toward the road in the lower half of the frame, or None if little road is visible.

    Uses the planner's own grey-road colour test; far rows weigh more than near ones.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
        return None
    height, width = frame.shape[:2]
    lower = frame[height // 2:].astype(np.int16)
    red, green, blue = lower[..., 0], lower[..., 1], lower[..., 2]
    road = (np.abs(red - green) <= 23) & (np.abs(blue - green) <= 26) & (green >= 14) & (green <= 245)
    if road.mean() < 0.05:
        return None
    weights = np.linspace(2.0, 1.0, road.shape[0])[:, None] * road
    centre = (weights * np.arange(width)[None, :]).sum() / weights.sum()
    offset = (centre - width / 2) / (width / 2)  # +1 = road to the right.
    return float(np.clip(-UNSTICK_GAIN * offset, -0.4, 0.4))  # Positive steering turns left.


class CameraPlannerBase:
    """The starter's weight-free CV planner, exposed like a loaded base policy.

    The planner returns a full stop when it cannot trace a road line ahead. In the
    dataset's Silverstone rollout that stalled the car for good. Instead, creep
    toward the visible road until the planner picks it up again.
    """

    policy = "cv_planner"

    def __init__(self) -> None:
        self._planner = CVPlanner()
        self.unstick_ticks = 0

    def choose_starting_tyre(self, race_info: dict) -> str:
        return default_starting_tyre(race_info)

    def drive(self, observation: Observation) -> Action:
        action = self._planner.drive(observation)
        if action.target_speed_mps > 0 or observation.phase == "preflight":
            return action
        steer = road_heading(observation.frame)
        if steer is None:
            return action
        self.unstick_ticks += 1
        return Action(steer, UNSTICK_SPEED_MPS)


class RaceDriver:
    def __init__(self) -> None:
        self.base = BaseDriver()
        self.craft = RaceCraft()
        self.planner = PitPlanner()
        self._last_steer = 0.0
        self._last_speed = 0.0
        self._still_ticks = 0
        self._has_moved = False
        self._recover_ticks = 0
        self._road_sign = 1.0
        self._lap_m = 0.0
        self._lap_no = None
        self._last_tick = None
        self.stall_pushes = 0
        self.last_info: dict[str, Any] = {}

    # Kept so existing tools that read ``drive.policy`` still work.
    @property
    def policy(self):
        return self.base.policy

    def load(self, weights_dir: Path | None) -> None:
        weights_dir = Path(weights_dir) if weights_dir is not None else None
        if weights_dir is not None and any((weights_dir / n).is_file() for n in LEARNED_CHECKPOINTS):
            self.base = BaseDriver()
            self.base.load(weights_dir)
        else:
            self.base = CameraPlannerBase()
        race = weights_dir / RACE_PARAMS_FILE if weights_dir else None
        strategy = weights_dir / STRATEGY_PARAMS_FILE if weights_dir else None
        self.craft = RaceCraft(RaceCraftParams.from_json(race) if race and race.is_file() else None)
        # The planner reads these module constants on every call.
        cv_planner_module._MAX_SPEED = self.craft.params.planner_max_speed_mps
        cv_planner_module._LATERAL_ACCEL = self.craft.params.planner_lateral_accel
        cv_planner_module._BRAKING = self.craft.params.planner_braking
        cv_planner_module._REACTION_S = self.craft.params.planner_reaction_s
        cv_planner_module._HORIZON_SPEED = self.craft.params.planner_horizon_speed_mps
        cv_planner_module._END_MARGIN = self.craft.params.planner_end_margin_m
        self.planner = PitPlanner(StrategyParams.from_json(strategy) if strategy and strategy.is_file() else None)
        self._warm_up()
        self._reset_race_state()  # Warm-up must leave no trace in the race.
        # Everything loaded so far lives for the whole run: move it out of the garbage
        # collector's reach so a full collection never has to walk it mid-session.
        gc.collect()
        gc.freeze()

    def _warm_up(self) -> None:
        """Run every per-tick path once before the first real step, so no first-call cost
        (lazy imports, NumPy dispatch caches, rarely used branches) can land mid-session.

        Covers: the vision planner, road_heading, race-craft with cars around, pit strategy
        with a race situation, the stall watchdog push and its recovery hold.
        """
        sky = np.zeros((240, 320, 3), np.uint8)
        sky[:] = (90, 140, 200)
        road = sky.copy()
        road[120:] = (40, 120, 40)  # Grass below the horizon ...
        rows = np.arange(120, 240)[:, None]
        half = 20 + (rows - 120) * 1.1  # ... and a grey road narrowing to the horizon,
        cols = np.arange(320)[None, :]
        road[120:][np.abs(cols - 160) < half] = (96, 96, 96)  # so both edges are in view.
        grass = np.zeros_like(sky)
        grass[:] = (40, 120, 40)  # No road: blind recovery path.
        try:
            from simulation.grand_prix.policy import CarState, OpponentReading, RaceSituation

            situation = RaceSituation(
                position=2, lap=1, total_laps=10, gap_ahead_m=3.0, gap_behind_m=3.0,
                grip_fraction=0.9, pit_window_open=True, pit_status="required",
                pit_requested=False, mandatory_stop_served=False,
            )
            cars = (
                OpponentReading(valid=True, range_m=3.0, longitudinal_m=3.0, lateral_m=0.1,
                                track_gap_m=3.0, closing_speed_mps=1.0, track_closing_speed_mps=1.0),
                OpponentReading(valid=True, range_m=2.0, longitudinal_m=-2.0, lateral_m=-0.3,
                                track_gap_m=-2.0, closing_speed_mps=-0.5, track_closing_speed_mps=-0.5),
            )
            car_state = CarState(track_limit_strikes=2)
        except Exception:  # noqa: BLE001 - older simulators: warm the simple paths only.
            situation, cars, car_state = None, (), None
        try:
            for _ in range(3):
                self.base.drive(Observation(road, 0.0, 0, "preflight"))
                road_heading(road)
                road_heading(grass)
            tick = 0
            # Moving, then stopped long enough for the watchdog to push, then moving again.
            for speed, frame in [(5.0, road)] * 5 + [(0.0, grass)] * (STALL_TICKS + 3) + [(3.0, grass)] * 3:
                tick += 1
                self.drive(Observation(frame, speed, tick, "race", situation=situation,
                                       opponents=cars, car_state=car_state))
        except Exception:  # noqa: BLE001 - warm-up must never block loading.
            pass

    def _reset_race_state(self) -> None:
        self.craft.reset()
        self.planner.reset()
        if hasattr(self.base, "unstick_ticks"):
            self.base.unstick_ticks = 0
        self._last_steer = self._last_speed = 0.0
        self._still_ticks, self._recover_ticks, self._has_moved = 0, 0, False
        self._road_sign = 1.0
        self._lap_m, self._lap_no, self._last_tick = 0.0, None, None
        self.stall_pushes = 0
        self.last_info = {}
        cv_planner_module._ZONE_SIDE[0] = 0
        cv_planner_module._LATERAL_ACCEL = self.craft.params.planner_lateral_accel
        cv_planner_module._BRAKING = self.craft.params.planner_braking
        cv_planner_module._LATERAL_OFFSET = 0.0
        cv_planner_module.reset_road_memory()  # Warm-up frames must not teach the road width.

    def _pit_lane_side(self, observation: Observation) -> int:
        """Odometer since the lap started (lap counter, else lap_length_m) -> pit-lane zone side."""
        tick = getattr(observation, "tick", None)
        v = observation.speed_mps if math.isfinite(observation.speed_mps) else 0.0
        if self._last_tick is not None and tick is not None and tick > self._last_tick:
            self._lap_m += max(0.0, v) * CONTROL_DT_S * min(tick - self._last_tick, 10)
        self._last_tick = tick
        lap = getattr(getattr(observation, "situation", None), "lap", None)
        params = self.craft.params
        if lap is not None:
            if self._lap_no is not None and lap > self._lap_no:
                self._lap_m = 0.0  # Crossed the line.
            self._lap_no = lap
        elif params.lap_length_m > 0 and self._lap_m >= params.lap_length_m:
            self._lap_m -= params.lap_length_m
        for start, end, keep in params.pit_lane_zones:
            if start <= self._lap_m <= end:
                self.last_info["pit_lane_zone"] = round(self._lap_m, 1)
                return 1 if keep > 0 else -1
        return 0

    def _stall_watchdog(self, observation: Observation, steer: float, speed: float) -> tuple[float, float]:
        v = observation.speed_mps if math.isfinite(observation.speed_mps) else 0.0
        if v >= 1.0:
            self._has_moved = True
        situation = getattr(observation, "situation", None)
        status = str(getattr(situation, "pit_status", "") or "").lower()
        if not self._has_moved or observation.phase == "preflight" or status in BUSY_PIT_STATES:
            self._still_ticks, self._recover_ticks = 0, 0
            return steer, speed
        if v >= STALL_SPEED_MPS:
            if self._still_ticks >= STALL_TICKS:
                self._recover_ticks = RECOVER_TICKS  # Just got going again: do not stop at once.
            self._still_ticks = 0
            if self._recover_ticks > 0:
                self._recover_ticks -= 1
                self.last_info["stall_recover"] = self._recover_ticks
                if speed <= 0.1:  # Planner blind: head for any visible road, else circle back to it.
                    heading = road_heading(observation.frame)
                    steer = heading if heading is not None else BLIND_STEER_RAD * self._road_sign
                    speed = RECOVER_MPS if heading is not None else RECOVER_BLIND_MPS
                speed = max(speed, RECOVER_MPS)
            return steer, speed
        self._still_ticks += 1
        if self._still_ticks < STALL_TICKS:
            return steer, speed
        if self._still_ticks == STALL_TICKS:
            self.stall_pushes += 1
        self.last_info["stall_watchdog"] = self._still_ticks
        stuck_for = self._still_ticks - STALL_TICKS
        if speed <= 0.1:  # The planner itself wants to stop: steer for any visible road.
            heading = road_heading(observation.frame)
            steer = heading if heading is not None else BLIND_STEER_RAD * self._road_sign
        if stuck_for >= STALL_WIGGLE_TICKS:  # Pushing but not moving: try the other lock, then back.
            steer = BLIND_STEER_RAD * self._road_sign * (1 if (stuck_for // 40) % 2 else -1)
        return steer, max(speed, STALL_PUSH_MPS)

    def choose_starting_tyre(self, race_info: dict) -> str:
        self.base.choose_starting_tyre(race_info)  # Lets the base policy record track length.
        self.craft.reset()
        self._still_ticks, self._has_moved = 0, False
        self._lap_m, self._lap_no, self._last_tick = 0.0, None, None
        cv_planner_module.reset_road_memory()
        return self.planner.start(race_info)

    def drive(self, observation: Observation) -> Action:
        # 1. Base vision policy. If it fails, hold the last command at reduced speed.
        cv_planner_module._ZONE_SIDE[0] = self._pit_lane_side(observation)
        strikes = getattr(getattr(observation, "car_state", None), "track_limit_strikes", 0) or 0
        grip_k, offset_k = STRIKE_CAUTION[min(max(int(strikes), 0), 4)]
        cv_planner_module._LATERAL_ACCEL = self.craft.params.planner_lateral_accel * grip_k
        cv_planner_module._LATERAL_OFFSET = self.craft.offset_m * offset_k  # Race-craft's line from the last tick.
        cv_planner_module._BRAKING = self.craft.planner_braking  # Gentler with a car close behind.
        try:
            base = self.base.drive(observation)
            steer, speed = float(base.steering_rad), float(base.target_speed_mps)
            if not (math.isfinite(steer) and math.isfinite(speed)):
                raise ValueError("non-finite base action")
        except Exception as error:  # noqa: BLE001 - a missed step is worse than a slow one.
            steer, speed = self._last_steer, 0.7 * self._last_speed
            self.last_info["base_error"] = repr(error)

        if speed > 0.1 and abs(steer) > 0.02:
            self._road_sign = math.copysign(1.0, steer)  # Which way the road bent when last seen.
        speed = self._steer_speed_cap(steer, speed)

        # 2. Race-craft: only acts when the radar sees cars.
        mode = "solo"
        try:
            decision = self.craft.adjust(
                steer, speed, speed_mps=observation.speed_mps,
                opponents=getattr(observation, "opponents", ()),
                situation=getattr(observation, "situation", None),
                car_state=getattr(observation, "car_state", None),
            )
            steer, speed, mode = decision.steering_rad, decision.target_speed_mps, decision.mode
        except Exception as error:  # noqa: BLE001
            self.last_info["racecraft_error"] = repr(error)

        # 3. Pit strategy: authoritative, with a hard deadline.
        try:
            pit, compound = self.planner.decide(observation, stuck_in_traffic=mode == "follow")
        except Exception as error:  # noqa: BLE001
            self.last_info["strategy_error"] = repr(error)
            pit, compound = self._emergency_pit(observation)

        steer = steer if math.isfinite(steer) else 0.0
        speed = max(0.0, speed) if math.isfinite(speed) else 0.0
        steer, speed = self._stall_watchdog(observation, steer, speed)
        self._last_steer, self._last_speed = steer, speed
        self.last_info.update(mode=mode, pit_reason=self.planner.last_reason)
        return Action(steer, speed, bool(pit), compound if pit else None)

    def _steer_speed_cap(self, steer: float, speed: float) -> float:
        limit = self.craft.params.steer_lateral_limit
        if limit <= 0 or not math.isfinite(steer) or abs(steer) < self.craft.params.steer_cap_min_rad:
            return speed
        cap = math.sqrt(limit * WHEELBASE_M / abs(math.tan(steer)))
        return min(speed, max(cap, MIN_CORNER_SPEED_MPS))

    @staticmethod
    def _emergency_pit(observation: Observation) -> tuple[bool, str | None]:
        """Planner crashed: still serve the mandatory stop on a different compound."""
        situation = getattr(observation, "situation", None)
        if situation is None or getattr(situation, "mandatory_stop_served", True):
            return False, None
        if getattr(situation, "pit_status", None) == "not_required":
            return False, None
        used = tuple(getattr(situation, "compounds_used", ()) or ())
        current = getattr(situation, "tyre_compound", "medium")
        fresh = [c for c in ("hard", "medium", "soft") if c not in used and c != current]
        return True, (fresh[0] if fresh else "hard")
