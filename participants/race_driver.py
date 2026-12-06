"""Official entry: base vision policy + race-craft rules + guaranteed pit strategy.

Optional tuning files in the staged weights directory (read at ``load``):
  race-params.json      -> RaceCraftParams overrides
  strategy-params.json  -> StrategyParams overrides
These let the research loop ship tuned rules with the weights, no code change.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from simulation.grand_prix.policy import Action, Observation

from . import cv_planner as cv_planner_module
from .cv_planner import Driver as CVPlanner
from .racecraft import RaceCraft, RaceCraftParams
from .strategy import PitPlanner, StrategyParams
from .tyre_strategy import choose_starting_tyre as default_starting_tyre
from .worker_policy import Driver as BaseDriver

RACE_PARAMS_FILE = "race-params.json"
STRATEGY_PARAMS_FILE = "strategy-params.json"
# Learned checkpoints the starter worker can load. If none is staged, drive with
# the weight-free camera planner instead.
LEARNED_CHECKPOINTS = ("grand-prix.weights.npz", "rookie.weights.npz", "track.weights.npz", "toy.weights.json")


UNSTICK_SPEED_MPS = 1.5
UNSTICK_GAIN = 0.35
WHEELBASE_M = 0.33
MIN_CORNER_SPEED_MPS = 1.5


def road_heading(frame) -> float | None:
    """Steering toward the road in the lower half of the frame, or None if little road is visible.

    Uses the planner's own grey-road colour test; far rows weigh more than near ones.
    """
    import numpy as np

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
        self.planner = PitPlanner(StrategyParams.from_json(strategy) if strategy and strategy.is_file() else None)
        self._warm_up()

    def _warm_up(self) -> None:
        """Run the vision path once on official-size frames so the first real step is not slow."""
        import numpy as np

        frame = np.zeros((240, 320, 3), np.uint8)
        frame[:] = (90, 140, 200)
        frame[120:] = (96, 96, 96)  # Grey road across the lower half.
        try:
            for _ in range(3):
                self.base.drive(Observation(frame, 0.0, 0, "preflight"))
                road_heading(frame)
        except Exception:  # noqa: BLE001 - warm-up must never block loading.
            pass

    def choose_starting_tyre(self, race_info: dict) -> str:
        self.base.choose_starting_tyre(race_info)  # Lets the base policy record track length.
        self.craft.reset()
        return self.planner.start(race_info)

    def drive(self, observation: Observation) -> Action:
        # 1. Base vision policy. If it fails, hold the last command at reduced speed.
        cv_planner_module._LATERAL_OFFSET = self.craft.offset_m  # Race-craft's line from the last tick.
        cv_planner_module._BRAKING = self.craft.planner_braking  # Gentler with a car close behind.
        try:
            base = self.base.drive(observation)
            steer, speed = float(base.steering_rad), float(base.target_speed_mps)
            if not (math.isfinite(steer) and math.isfinite(speed)):
                raise ValueError("non-finite base action")
        except Exception as error:  # noqa: BLE001 - a missed step is worse than a slow one.
            steer, speed = self._last_steer, 0.7 * self._last_speed
            self.last_info["base_error"] = repr(error)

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
