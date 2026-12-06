"""Race-craft layer: radar rules that adjust a base policy's steering and target speed.

The vision policy decides the racing line and the solo pace. This layer only
intervenes when other cars are near: it follows safely, uses the tow, pulls out
to overtake on straights, gives room side by side, covers a car behind, and
lifts in corners when in dirty air. It never raises speed except to use a tow
on a straight.

Gaps are measured in seconds (distance / own speed), so the same parameters
work at any car or track scale. Every number lives in ``RaceCraftParams`` so it
can be tuned automatically; ``RaceCraftParams.from_json`` loads overrides from
the staged weights directory.

Radar sign conventions are not documented in the starter. They are isolated
in the constants below; verify them against the simulator before racing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
import json
import math
from pathlib import Path
from typing import Any, Iterable

# --- Radar conventions (verify against simulation.grand_prix.policy) -------
LONGITUDINAL_SIGN = 1.0  # +1 if longitudinal_m > 0 means the other car is ahead.
LATERAL_SIGN = 1.0       # +1 if lateral_m > 0 means the other car is to our left.
CLOSING_SIGN = 1.0       # +1 if closing_speed_mps > 0 means the gap is shrinking.
STEER_LEFT_SIGN = 1.0    # +1 if positive steering turns left (starter RULES.md says so).

DEFAULT_CAR_LENGTH_M = 0.58  # Fallbacks when the radar omits chassis size.
DEFAULT_CAR_WIDTH_M = 0.31

# Pit states during which the car should hold its line (no lateral moves).
# Pit phases seen in official telemetry; lateral moves stay off only while in them.
BUSY_PIT_STATES = {"approach", "entering", "serving", "exiting", "merging", "in_pit", "pitting"}


@dataclass
class RaceCraftParams:
    enabled: bool = True
    max_steer_rad: float = 0.4

    # Pace: scale the base policy's target speed, then cap it (0 = no cap).
    # Applies solo too, so the research loop can tune pace without retraining.
    speed_scale: float = 1.0
    speed_cap_mps: float = 0.0

    # Camera-planner limits (only used when no trained model is staged).
    # 6.8 m/s and 4.2 m/s^2 are the planner's own defaults.
    planner_max_speed_mps: float = 6.8
    planner_lateral_accel: float = 4.2
    planner_braking: float = 3.4
    planner_reaction_s: float = 0.25
    planner_horizon_speed_mps: float = 1.6  # Speed assumed where the visible road ends (blind corner).
    planner_end_margin_m: float = 0.6  # Braking distance kept back from the speed-limit points.
    # Cap speed by the steering actually commanded: v <= sqrt(limit * wheelbase / tan|steer|).
    # Bounds real sideways force on corner exits, where the official tyre model slides wide.
    # 0 disables it.
    steer_lateral_limit: float = 0.0
    steer_cap_min_rad: float = 0.02  # Ignore steering below this (straight-line corrections).

    # Following: keep at least this time gap to an aligned car ahead.
    follow_gap_s: float = 0.32
    follow_gain: float = 1.5          # (m/s) of speed per metre of gap error.
    emergency_ttc_s: float = 0.6      # Brake to the leader's speed below this time-to-contact.
    lateral_clearance: float = 1.25   # Cars "overlap" if |lateral| < clearance * mean width.

    # Corners vs straights, judged from the base policy's own steering.
    straight_steer_rad: float = 0.05
    corner_steer_rad: float = 0.10

    # Slipstream: wake runs to 1.0 s; tow is zero below 0.30 s and full from 0.60 s.
    tow_min_gap_s: float = 0.30
    tow_max_gap_s: float = 1.00
    tow_speed_bonus_mps: float = 0.6

    # Dirty air: lift in corners behind a car.
    dirty_air_gap_s: float = 1.0
    dirty_air_slowdown: float = 0.06

    # Grip: scale corner speed by grip_fraction ** exponent (0 disables).
    grip_speed_exponent: float = 0.0

    # Overtaking.
    overtake: bool = True
    overtake_gap_s: float = 0.7       # Start the move inside this gap.
    overtake_min_closing_mps: float = 0.1
    overtake_steer_rad: float = 0.035
    overtake_hold_ticks: int = 25     # Keep the chosen side for at least this long.

    # Side by side: steer gently away from an overlapping car.
    side_by_side_steer_rad: float = 0.03

    # Defending: drift toward a closing car behind, only on straights.
    defend: bool = True
    defend_gap_s: float = 0.6
    defend_min_closing_mps: float = 0.2
    defend_steer_rad: float = 0.015

    # Back off aggression when damaged.
    cautious_damage: float = 0.5
    # Passing line: shift the planner's whole line sideways (metres, + left) to pass a
    # slower car or make room for one alongside. 0 disables it.
    pass_offset_m: float = 0.0
    pass_trigger_m: float = 5.0      # Start moving over when this close behind a blocker.
    pass_offset_rate_m: float = 0.02  # Line shift per tick (20 Hz -> 0.4 m/s sideways).
    pass_hold_ticks: int = 30         # Keep the line this long after the last reason to.
    make_room_rate_m: float = 0.06    # Faster line shift when a car is beside us.
    pass_corner_steer_rad: float = 0.2  # Shift shrinks with steering (to 30% at this angle).
    squeeze_yield: bool = True  # Side by side into a corner: hold our line and drop back.
    squeeze_drop_mps: float = 0.6
    squeeze_min_speed_mps: float = 1.5
    follow_braking_mps2: float = 0.0  # >0: brake this gently while a car is close behind us.
    # Back-markers: a much slower car close ahead may brake or weave at any moment.
    # Treat it as in our path within this sideways band, and never close faster than we could
    # stop in the clear gap (relative speed <= sqrt(2 * stop_decel * (gap - margin))). 0 disables.
    backmarker_closing_mps: float = 1.0
    backmarker_band_m: float = 0.0
    backmarker_range_m: float = 8.0
    backmarker_min_gap_m: float = 0.0  # Wide band only while the clear gap is above this (then finish the pass).
    stop_decel_mps2: float = 0.0
    stop_margin_m: float = 0.4
    # Early pass on a back-marker: start moving to the open side this far back (0: use
    # pass_trigger_m), and move this far over (0: use pass_offset_m).
    backmarker_trigger_m: float = 0.0
    backmarker_offset_m: float = 0.0
    # Never park behind another car. A car ahead going slower than crawl_speed_mps (stopped,
    # pitting, crashed) is driven around on the open side, and race-craft never asks for less
    # than crawl speed unless that car is straight in front and very close. If we sit below
    # 0.5 m/s for stuck_ticks with a car near, force a pull-away on the open side.
    # Known pit lanes beside the track: [start_m, end_m, keep] by distance driven since the lap
    # started; keep +1 = stay on the left edge (pit lane on the right), -1 = the right edge.
    # Official Spa practice drifted into the pit lane at 150-180 m every lap: [[135, 195, 1]].
    pit_lane_zones: list = field(default_factory=list)
    lap_length_m: float = 0.0  # Distance driven per lap, to wrap the odometer when no lap counter.
    never_park: bool = False
    crawl_speed_mps: float = 1.5
    creep_speed_mps: float = 0.5
    stuck_ticks: int = 15
    unstick_ticks: int = 40
    behind_window_m: float = 5.0
    behind_hold_ticks: int = 20

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "RaceCraftParams":
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(f"unknown race-craft parameters: {', '.join(unknown)}")
        params = cls()
        for name, value in values.items():
            kind = type(getattr(params, name))
            setattr(params, name, [list(map(float, z)) for z in value] if name == "pit_lane_zones" else kind(value))
        return params

    @classmethod
    def from_json(cls, path: Path) -> "RaceCraftParams":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Car:
    """One valid radar reading in our frame: +ahead, +left, +closing."""

    ahead_m: float
    left_m: float
    closing_mps: float
    length_m: float
    width_m: float


def _get(reading: Any, name: str, default: float = 0.0) -> Any:
    if isinstance(reading, dict):
        return reading.get(name, default)
    return getattr(reading, name, default)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def parse_radar(opponents: Iterable[Any] | None) -> list[Car]:
    """Convert raw radar slots into ``Car`` records, dropping invalid ones."""
    cars = []
    for reading in opponents or ():
        if not _get(reading, "valid", False):
            continue
        ahead = LONGITUDINAL_SIGN * _finite(_get(reading, "longitudinal_m"))
        left = LATERAL_SIGN * _finite(_get(reading, "lateral_m"))
        range_m = _finite(_get(reading, "range_m"))
        # A reading with a range but no position has no usable geometry.
        if abs(ahead) < 1e-3 and abs(left) < 1e-3 and range_m > 0.1:
            continue
        cars.append(Car(
            ahead_m=ahead,
            left_m=left,
            closing_mps=CLOSING_SIGN * _finite(_get(reading, "closing_speed_mps")),
            length_m=_finite(_get(reading, "length_m"), DEFAULT_CAR_LENGTH_M) or DEFAULT_CAR_LENGTH_M,
            width_m=_finite(_get(reading, "width_m"), DEFAULT_CAR_WIDTH_M) or DEFAULT_CAR_WIDTH_M,
        ))
    return cars


@dataclass
class RaceCraftDecision:
    steering_rad: float
    target_speed_mps: float
    mode: str = "solo"
    notes: list[str] = field(default_factory=list)
    lateral_offset_m: float = 0.0


class RaceCraft:
    """Stateful rule layer. Call ``reset()`` between sessions."""

    def __init__(self, params: RaceCraftParams | None = None) -> None:
        self.params = params or RaceCraftParams()
        self.reset()

    def reset(self) -> None:
        self._side = 0.0          # Chosen overtaking side: +1 left, -1 right.
        self._side_ticks = 0
        self._pass_side = 0.0     # Passing-line side: +1 left, -1 right.
        self._fast = False
        self._corner_scale = 1.0
        self._pass_hold = 0
        self._stuck = 0
        self._unstick = 0
        self._ticks = 0
        self._wide = False
        self._no_shrink = False
        self._behind_ticks = 0
        self.offset_m = 0.0       # Current line shift handed to the planner (+ left).

    def adjust(self, steering_rad: float, target_speed_mps: float, *, speed_mps: float,
               opponents: Iterable[Any] | None = None, situation: Any = None,
               car_state: Any = None) -> RaceCraftDecision:
        p = self.params
        steer = _finite(steering_rad)
        target = max(0.0, _finite(target_speed_mps))
        decision = RaceCraftDecision(steer, target)
        if not p.enabled:
            return decision
        target *= p.speed_scale
        if p.speed_cap_mps > 0:
            target = min(target, p.speed_cap_mps)
        decision.target_speed_mps = target

        cars = parse_radar(opponents)
        self._ticks += 1
        close_behind = any(-self.params.behind_window_m <= c.ahead_m < -0.5 * c.length_m and abs(c.left_m) < 1.5
                           for c in cars)
        self._behind_ticks = self.params.behind_hold_ticks if close_behind else max(0, self._behind_ticks - 1)
        speed = max(_finite(speed_mps), 0.0)
        own_width = DEFAULT_CAR_WIDTH_M

        # Grip scaling in corners applies even without traffic.
        grip = _finite(_get(situation, "grip_fraction", 1.0), 1.0) if situation is not None else 1.0
        cornering = abs(steer) >= p.corner_steer_rad
        straight = abs(steer) <= p.straight_steer_rad
        if p.grip_speed_exponent > 0 and cornering and 0 < grip < 1:
            target *= grip ** p.grip_speed_exponent
            decision.notes.append("grip")

        if not cars:
            self._decay_side()
            self._update_offset(None)
            decision.target_speed_mps = target
            decision.lateral_offset_m = self.offset_m
            return decision

        damage = _finite(_get(car_state, "damage_fraction", 0.0)) if car_state is not None else 0.0
        cautious = damage >= p.cautious_damage
        pit_busy = self._pit_busy(situation)
        lateral_allowed = not pit_busy

        def overlaps(car: Car) -> bool:
            return abs(car.left_m) < p.lateral_clearance * 0.5 * (own_width + car.width_m)

        def gap_s(distance_m: float) -> float:
            return max(distance_m, 0.0) / max(speed, 1.0)

        ahead = [c for c in cars if c.ahead_m > 0.5 * c.length_m]
        behind = [c for c in cars if c.ahead_m < -0.5 * c.length_m]
        alongside = [c for c in cars if abs(c.ahead_m) <= 0.5 * c.length_m + 0.5 * DEFAULT_CAR_LENGTH_M]

        steer_bias = 0.0
        mode = "traffic"

        # 1. Nearest car ahead that we would hit if we held our line.
        def backmarker(car: Car) -> bool:
            return (p.backmarker_band_m > 0 and car.closing_mps > p.backmarker_closing_mps
                    and car.ahead_m - car.length_m <= p.backmarker_range_m
                    and car.ahead_m - car.length_m > p.backmarker_min_gap_m
                    and abs(car.left_m) < p.backmarker_band_m)

        blockers = sorted((c for c in ahead if overlaps(c) or backmarker(c)), key=lambda c: c.ahead_m)
        leader = blockers[0] if blockers else None
        if leader is not None:
            clear_m = leader.ahead_m - leader.length_m
            leader_speed = max(0.0, speed - leader.closing_mps)
            lead_gap = gap_s(clear_m)

            # Safe-following cap: gap controller on the time gap.
            desired_m = leader_speed * p.follow_gap_s + 0.5 * leader.length_m
            cap = leader_speed + p.follow_gain * (clear_m - desired_m)
            if p.stop_decel_mps2 > 0:
                cap = min(cap, leader_speed + math.sqrt(2.0 * p.stop_decel_mps2 * max(0.0, clear_m - p.stop_margin_m)))
            if leader.closing_mps > 0 and clear_m / leader.closing_mps < p.emergency_ttc_s:
                cap = min(cap, leader_speed * 0.9)
                decision.notes.append("emergency")
            if cap < target:
                target = max(0.0, cap)
                decision.notes.append("follow")
                mode = "follow"

            # Tow: on a straight in the wake, ask for more speed (the sim caps it).
            if straight and p.tow_min_gap_s <= lead_gap <= p.tow_max_gap_s and "follow" not in decision.notes:
                target += p.tow_speed_bonus_mps
                decision.notes.append("tow")
                mode = "tow"

            # Dirty air: lift a little in corners.
            if cornering and lead_gap <= p.dirty_air_gap_s:
                target *= 1.0 - p.dirty_air_slowdown
                decision.notes.append("dirty-air")

            # Overtake: pull out on a straight when close and faster.
            if (p.overtake and not cautious and lateral_allowed and straight
                    and lead_gap <= p.overtake_gap_s
                    and (leader.closing_mps >= p.overtake_min_closing_mps or "tow" in decision.notes)):
                if self._side_ticks <= 0 or self._side == 0.0:
                    # Go to the side the leader is not on; default to the inside of our steering.
                    if abs(leader.left_m) > 0.05 * leader.width_m:
                        self._side = -math.copysign(1.0, leader.left_m)
                    else:
                        self._side = math.copysign(1.0, steer * STEER_LEFT_SIGN) if steer else 1.0
                self._side_ticks = p.overtake_hold_ticks
                steer_bias += self._side * p.overtake_steer_rad * STEER_LEFT_SIGN
                decision.notes.append("overtake")
                mode = "overtake"

        # 2. Side by side: make room, never turn in on a car alongside.
        for car in alongside:
            if abs(car.left_m) < 2.5 * (own_width + car.width_m) and lateral_allowed:
                away = -math.copysign(1.0, car.left_m) if car.left_m else 0.0
                steer_bias += away * p.side_by_side_steer_rad * STEER_LEFT_SIGN
                # Cancel any part of the base steering that points at the car.
                toward = math.copysign(1.0, car.left_m) * STEER_LEFT_SIGN
                if steer * toward > 0 and abs(car.left_m) < 1.5 * (own_width + car.width_m):
                    steer *= 0.5
                decision.notes.append("side-by-side")
                mode = "side-by-side"

        # 3. Defend: cover a closing car behind, on straights, before it is alongside.
        if p.defend and not cautious and lateral_allowed and straight and not alongside and leader is None:
            threats = [c for c in behind
                       if c.closing_mps >= p.defend_min_closing_mps and gap_s(-c.ahead_m) <= p.defend_gap_s]
            if threats:
                threat = max(threats, key=lambda c: c.ahead_m)  # Closest behind.
                if abs(threat.left_m) > 0.25 * threat.width_m:
                    steer_bias += math.copysign(1.0, threat.left_m) * p.defend_steer_rad * STEER_LEFT_SIGN
                    decision.notes.append("defend")
                    mode = "defend"

        # 4. Passing line: actually move over, and hold it, instead of a one-tick nudge.
        # Full shift on straights only; in corners a shifted line runs off the outside.
        self._corner_scale = max(0.3, 1.0 - abs(steer) / p.pass_corner_steer_rad) if p.pass_corner_steer_rad > 0 else 1.0
        want = None
        if p.pass_offset_m > 0 and lateral_allowed:
            slow_ahead = (leader is not None and p.backmarker_trigger_m > 0
                          and leader.closing_mps > p.backmarker_closing_mps
                          and leader.ahead_m - leader.length_m <= p.backmarker_trigger_m)
            self._wide = (slow_ahead and p.backmarker_offset_m > 0) or (self._wide and self._pass_hold > 0)
            if leader is not None and not cautious and (slow_ahead or (
                    leader.ahead_m - leader.length_m <= p.pass_trigger_m
                    and ("follow" in decision.notes or leader.closing_mps > 0.05))):
                if self._pass_side == 0.0:
                    self._pass_side = (-math.copysign(1.0, leader.left_m) if abs(leader.left_m) > 0.05 else 1.0)
                want = self._pass_side
                decision.notes.append("passing-line")
            close = [c for c in cars if -2.0 * c.length_m <= c.ahead_m <= p.pass_trigger_m and abs(c.left_m) < 1.2]
            # Beside us, or overlapping from just behind: make room early and fast.
            # A car closing fast from behind counts earlier: allow ~0.6 s of its closing speed.
            beside = [c for c in cars
                      if -(2.0 * c.length_m + 0.6 * max(0.0, c.closing_mps)) <= c.ahead_m <= c.length_m
                      and abs(c.left_m) < 0.9]
            self._fast = bool(beside)
            if beside:
                car = min(beside, key=lambda c: abs(c.left_m))
                side = -math.copysign(1.0, car.left_m) if car.left_m else (self._pass_side or 1.0)
                if want is None or side != want:
                    self._pass_side, want = side, side
                decision.notes.append("make-room")
            if want is not None:
                self._pass_hold = p.pass_hold_ticks
            elif close and self._pass_side:
                want = self._pass_side  # Still next to or just behind the car: keep the line.
            # Side by side into a corner: easing back to the racing line would cut across the
            # other car. Keep our line, and if we are not clearly ahead, drop back behind it.
            if p.squeeze_yield and self._corner_scale < 0.7 and self.offset_m:
                squeezed = [c for c in cars
                            if -1.0 * c.length_m <= c.ahead_m <= 1.5 * c.length_m
                            and abs(c.left_m) < 1.2 and c.left_m * self.offset_m < 0]
                if squeezed:
                    self._no_shrink = True
                    car = min(squeezed, key=lambda c: abs(c.ahead_m))
                    their = max(0.0, speed - car.closing_mps)
                    target = min(target, max(p.squeeze_min_speed_mps, their - p.squeeze_drop_mps))
                    decision.notes.append("squeeze-yield")
        if p.never_park and lateral_allowed and self._ticks > 100:  # Not in the standing start.
            want, target = self._never_park(cars, leader, speed, target, want, own_width, decision)
        self._update_offset(want)
        decision.lateral_offset_m = self.offset_m

        if "overtake" not in decision.notes:
            self._decay_side()
        decision.steering_rad = max(-p.max_steer_rad, min(p.max_steer_rad, steer + steer_bias))
        decision.target_speed_mps = max(0.0, target)
        decision.mode = mode
        return decision

    @property
    def planner_braking(self) -> float:
        """Braking for the camera planner: gentler and earlier while a car is close behind."""
        p = self.params
        if p.follow_braking_mps2 > 0 and self._behind_ticks > 0:
            return min(p.planner_braking, p.follow_braking_mps2)
        return p.planner_braking

    def _never_park(self, cars, leader, speed, target, want, own_width, decision):
        p = self.params
        near = [c for c in cars if -c.length_m <= c.ahead_m <= p.backmarker_range_m + c.length_m]
        if not near:
            self._stuck, self._unstick = 0, 0
            return want, target
        front = leader or min((c for c in near if c.ahead_m > 0), key=lambda c: c.ahead_m, default=None)
        front_speed = max(0.0, speed - front.closing_mps) if front is not None else 99.0
        self._stuck = self._stuck + 1 if speed < 0.5 and target < p.crawl_speed_mps else 0
        if self._stuck >= p.stuck_ticks:
            self._unstick, self._stuck = p.unstick_ticks, 0
        parked_car = front is not None and front_speed < p.crawl_speed_mps
        if not (parked_car or self._unstick > 0):
            return want, target
        if self._unstick > 0:
            self._unstick -= 1
            decision.notes.append("unstick")
        else:
            decision.notes.append("go-around")
        ref = front or min(near, key=lambda c: abs(c.ahead_m))
        if self._pass_side == 0.0 or (abs(ref.left_m) > 0.05 and self._pass_side * ref.left_m > 0):
            self._pass_side = -math.copysign(1.0, ref.left_m) if abs(ref.left_m) > 0.05 else 1.0
        want = self._pass_side
        self._pass_hold = p.pass_hold_ticks
        self._wide = p.backmarker_offset_m > 0
        self._fast = True
        in_front = (ref.ahead_m > 0 and abs(ref.left_m) < 1.1 * own_width
                    and ref.ahead_m - ref.length_m < p.stop_margin_m)
        return want, max(target, p.creep_speed_mps if in_front else p.crawl_speed_mps)

    def _update_offset(self, want: float | None) -> None:
        p = self.params
        if want is None:
            if self._pass_hold > 0:
                self._pass_hold -= 1
                want = self._pass_side
            else:
                self._pass_side = 0.0
                want = 0.0
        goal = want * (p.backmarker_offset_m if self._wide else p.pass_offset_m) * self._corner_scale
        if self._no_shrink and self.offset_m and abs(goal) < abs(self.offset_m) and goal * self.offset_m >= 0:
            goal = self.offset_m  # Do not move back toward a car alongside.
        self._no_shrink = False
        rate = p.make_room_rate_m if self._fast else p.pass_offset_rate_m
        self._fast = False
        self._corner_scale = 1.0
        step = max(-rate, min(rate, goal - self.offset_m))
        self.offset_m += step

    def _decay_side(self) -> None:
        if self._side_ticks > 0:
            self._side_ticks -= 1
        else:
            self._side = 0.0

    @staticmethod
    def _pit_busy(situation: Any) -> bool:
        if situation is None:
            return False
        if _get(situation, "pit_requested", False):
            return True  # Heading for the pit entry: hold the line.
        status = str(_get(situation, "pit_status", "") or "").lower()
        return status in BUSY_PIT_STATES
