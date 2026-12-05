"""Minimal stand-in for ``simulation.grand_prix.policy`` when the scoring checkout is absent.

Field order mirrors the starter's own tests. Installed only if the real
package cannot be imported; never used by the submitted driver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
import types
from typing import Any

OPPONENT_SLOTS = 4


@dataclass
class Action:
    steering_rad: float
    target_speed_mps: float
    pit_request: bool = False
    pit_compound: str | None = None


@dataclass
class CarState:
    damage_fraction: float = 0.0
    tyre_wear: float = 0.0
    track_limit_strikes: int = 0
    tyre_compound: str = "medium"


@dataclass
class OpponentReading:
    valid: bool = False
    range_m: float = 0.0
    longitudinal_m: float = 0.0
    lateral_m: float = 0.0
    side: float = 0.0
    track_gap_m: float = 0.0
    closing_speed_mps: float = 0.0
    track_closing_speed_mps: float = 0.0
    relative_heading_rad: float = 0.0
    length_m: float = 0.58
    width_m: float = 0.31


@dataclass
class RaceSituation:
    position: int
    lap: int
    total_laps: int
    gap_ahead_m: float | None
    gap_behind_m: float | None
    grip_fraction: float
    pit_window_open: bool
    pit_status: str
    pit_requested: bool
    mandatory_stop_served: bool
    pit_compound_requested: str | None = None
    tyre_compound: str = "medium"
    tyre_age_laps: float = 0.0
    compounds_used: tuple = ()
    track_degradation: float = 1.0
    track_abrasion: float = 1.0
    two_compound_satisfied: bool = False


@dataclass
class Observation:
    frame: Any
    speed_mps: float
    tick: int
    phase: str
    tyre_wear: float | None = None
    situation: RaceSituation | None = None
    car_state: CarState | None = None
    previous_frame: Any = None
    opponents: tuple = field(default_factory=lambda: tuple(OpponentReading() for _ in range(OPPONENT_SLOTS)))


def install() -> bool:
    """Install the stub if needed. Returns True when the stub is in use."""
    try:
        import simulation.grand_prix.policy  # noqa: F401
        return False
    except ImportError:
        pass
    policy = types.ModuleType("simulation.grand_prix.policy")
    for name in ("Action", "CarState", "Observation", "OpponentReading", "RaceSituation", "OPPONENT_SLOTS"):
        setattr(policy, name, globals()[name])
    simulation = types.ModuleType("simulation")
    grand_prix = types.ModuleType("simulation.grand_prix")
    simulation.grand_prix, grand_prix.policy = grand_prix, policy
    sys.modules.update({"simulation": simulation, "simulation.grand_prix": grand_prix,
                        "simulation.grand_prix.policy": policy})
    return True
