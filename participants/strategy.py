"""Pit strategy with a guaranteed mandatory stop.

A car that never pits scores zero, so the mandatory stop is not left to a
model. ``PitPlanner`` picks the stop lap from tyre wear (via
``tyre_strategy``), and an unconditional deadline forces the stop before the
pit window closes. Once a stop is queued, the request is latched (same
compound) until the stop is served, and it never asks for a second stop unless
``allow_second_stop`` is set.

Laps are 1-based (``situation.lap`` is the lap in progress), as in the starter
tests.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, asdict
import json
from pathlib import Path
from typing import Any, Mapping

from .tyre_strategy import (
    COMPOUNDS,
    DEFAULT_COMPOUND_SPECS,
    choose_pit_compound,
    choose_starting_tyre,
    recommend_pit_action,
)


@dataclass
class StrategyParams:
    # Force the stop this many laps before the last window lap (two chances).
    deadline_margin_laps: int = 1
    # Undercut: pit early when stuck in traffic and the tyres are part-used.
    undercut: bool = False
    undercut_min_wear: float = 0.35
    undercut_stuck_ticks: int = 60
    # A second, optional stop only when tyres pass the cliff with laps to go.
    allow_second_stop: bool = False
    # Ask for the mandatory stop as soon as the window opens. A car that never pits scores zero,
    # so serving the stop early leaves the most laps to retry if a request is not served.
    early_stop: bool = False

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "StrategyParams":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown strategy parameters: {', '.join(unknown)}")
        params = cls()
        for name, value in values.items():
            setattr(params, name, type(getattr(params, name))(value))
        return params

    @classmethod
    def from_json(cls, path: Path) -> "StrategyParams":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class PitPlanner:
    def __init__(self, params: StrategyParams | None = None) -> None:
        self.params = params or StrategyParams()
        self.reset()

    def reset(self) -> None:
        self.race_info: dict[str, Any] = {}
        self.track_length_m = 400.0
        self.latched_compound: str | None = None
        self.stops_seen = 0
        self.stuck_ticks = 0
        self.last_reason = "none"

    # -- before the race --------------------------------------------------
    def start(self, race_info: Mapping[str, Any]) -> str:
        self.reset()
        self.race_info = dict(race_info or {})
        self.track_length_m = float(self.race_info.get("track_length_m", 400.0))
        return choose_starting_tyre(self.race_info)

    # -- every tick -------------------------------------------------------
    def window(self, situation: Any) -> tuple[int, int]:
        total = int(_get(situation, "total_laps", self.race_info.get("total_laps", 10)) or 10)
        start = int(self.race_info.get("pit_window_start_lap", 2))
        end = int(self.race_info.get("pit_window_end_lap", max(start, total - 1)))
        return max(1, start), max(start, min(end, total))

    def deadline_lap(self, situation: Any) -> int:
        start, end = self.window(situation)
        return max(start, end - self.params.deadline_margin_laps)

    def stop_owed(self, situation: Any) -> bool:
        served = bool(_get(situation, "mandatory_stop_served", False))
        used = tuple(_get(situation, "compounds_used", ()) or ())
        satisfied = bool(_get(situation, "two_compound_satisfied", len(set(used)) >= 2))
        needs_two = bool(self.race_info.get("mandatory_two_compounds", True))
        return not served or (needs_two and not satisfied)

    def pick_compound(self, situation: Any) -> str:
        current = str(_get(situation, "tyre_compound", "medium") or "medium")
        used = tuple(_get(situation, "compounds_used", (current,)) or (current,))
        satisfied = bool(_get(situation, "two_compound_satisfied", len(set(used)) >= 2))
        total = int(_get(situation, "total_laps", 10) or 10)
        lap = int(_get(situation, "lap", 1) or 1)
        available = tuple(self.race_info.get("available_compounds") or COMPOUNDS)
        compound = choose_pit_compound(
            current_compound=current,
            compounds_used=used,
            remaining_laps=max(1, total - lap),
            track_degradation=float(_get(situation, "track_degradation", 1.0) or 1.0),
            total_laps=total,
            track_length_m=self.track_length_m,
            two_compound_satisfied=satisfied,
        )
        # Belt and braces: a stop that does not change compound fails the rule.
        if not satisfied and (compound in used or compound not in available):
            fresh = [c for c in available if c not in used] or [c for c in COMPOUNDS if c not in used]
            compound = fresh[0] if fresh else compound
        return compound

    def decide(self, observation: Any, *, stuck_in_traffic: bool = False) -> tuple[bool, str | None]:
        situation = _get(observation, "situation")
        if situation is None:  # Solo practice / qualifying: no pit simulation.
            self.last_reason = "no-situation"
            return False, None
        if _get(situation, "pit_status", None) == "not_required":  # Time trials: never pit.
            self.latched_compound = None
            self.last_reason = "not-required"
            return False, None

        owed = self.stop_owed(situation)
        if not owed:
            self.latched_compound = None
            if self.params.allow_second_stop:
                pit, compound = recommend_pit_action(observation, track_length_m=self.track_length_m)
                self.last_reason = "second-stop" if pit else "done"
                return pit, compound
            self.last_reason = "done"
            return False, None

        # Already queued: keep asking with the same compound until served.
        if self.latched_compound is not None or _get(situation, "pit_requested", False):
            if self.latched_compound is None:
                self.latched_compound = _get(situation, "pit_compound_requested") or self.pick_compound(situation)
            self.last_reason = "latched"
            return True, self.latched_compound

        lap = int(_get(situation, "lap", 1) or 1)
        window_open = bool(_get(situation, "pit_window_open", False))
        _, end = self.window(situation)

        reason = None
        if lap >= self.deadline_lap(situation):
            reason = "deadline"
        elif window_open and self.params.early_stop:
            reason = "early"
        elif window_open:
            pit, _ = recommend_pit_action(observation, track_length_m=self.track_length_m)
            if pit:
                reason = "wear"
            elif self.params.undercut and self._undercut(observation, stuck_in_traffic):
                reason = "undercut"
        # Window already past our computed end but stop still owed: always ask.
        if reason is None and lap >= end:
            reason = "last-chance"

        if reason is None:
            self.last_reason = "wait"
            return False, None
        self.latched_compound = self.pick_compound(situation)
        self.last_reason = reason
        return True, self.latched_compound

    def _undercut(self, observation: Any, stuck: bool) -> bool:
        self.stuck_ticks = self.stuck_ticks + 1 if stuck else 0
        wear = _get(observation, "tyre_wear")
        if wear is None:
            wear = _get(_get(observation, "car_state"), "tyre_wear", 0.0)
        return self.stuck_ticks >= self.params.undercut_stuck_ticks and float(wear or 0) >= self.params.undercut_min_wear


__all__ = ["PitPlanner", "StrategyParams", "DEFAULT_COMPOUND_SPECS"]
