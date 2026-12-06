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


class CameraPlannerBase:
    """The starter's weight-free CV planner, exposed like a loaded base policy."""

    policy = "cv_planner"

    def __init__(self) -> None:
        self._planner = CVPlanner()

    def choose_starting_tyre(self, race_info: dict) -> str:
        return default_starting_tyre(race_info)

    def drive(self, observation: Observation) -> Action:
        return self._planner.drive(observation)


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
        self.planner = PitPlanner(StrategyParams.from_json(strategy) if strategy and strategy.is_file() else None)

    def choose_starting_tyre(self, race_info: dict) -> str:
        self.base.choose_starting_tyre(race_info)  # Lets the base policy record track length.
        self.craft.reset()
        return self.planner.start(race_info)

    def drive(self, observation: Observation) -> Action:
        # 1. Base vision policy. If it fails, hold the last command at reduced speed.
        try:
            base = self.base.drive(observation)
            steer, speed = float(base.steering_rad), float(base.target_speed_mps)
            if not (math.isfinite(steer) and math.isfinite(speed)):
                raise ValueError("non-finite base action")
        except Exception as error:  # noqa: BLE001 - a missed step is worse than a slow one.
            steer, speed = self._last_steer, 0.7 * self._last_speed
            self.last_info["base_error"] = repr(error)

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

    @staticmethod
    def _emergency_pit(observation: Observation) -> tuple[bool, str | None]:
        """Planner crashed: still serve the mandatory stop on a different compound."""
        situation = getattr(observation, "situation", None)
        if situation is None or getattr(situation, "mandatory_stop_served", True):
            return False, None
        used = tuple(getattr(situation, "compounds_used", ()) or ())
        current = getattr(situation, "tyre_compound", "medium")
        fresh = [c for c in ("hard", "medium", "soft") if c not in used and c != current]
        return True, (fresh[0] if fresh else "hard")
