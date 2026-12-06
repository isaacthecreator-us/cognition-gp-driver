"""Tests for the race-craft and pit-strategy layers. Run: python -m unittest test_race_layers"""

import itertools
import unittest

from tests import sim_stub

sim_stub.install()

import numpy as np  # noqa: E402

from participants.race_driver import RaceDriver  # noqa: E402
from participants.racecraft import RaceCraft, RaceCraftParams, parse_radar  # noqa: E402
from participants.strategy import PitPlanner, StrategyParams  # noqa: E402
from simulation.grand_prix.policy import (  # noqa: E402
    Action, CarState, Observation, OpponentReading, RaceSituation,
)

FRAME = np.zeros((8, 8, 3), np.uint8)


def car(ahead, left=0.0, closing=0.0):
    return OpponentReading(valid=True, range_m=float(np.hypot(ahead, left)), longitudinal_m=ahead,
                           lateral_m=left, closing_speed_mps=closing)


def situation(lap=1, total=10, *, open_=True, requested=False, served=False, compound="medium",
              used=None, satisfied=False, grip=1.0, status="pending"):
    return RaceSituation(3, lap, total, 5.0, 5.0, grip, open_, status, requested, served,
                         tyre_compound=compound, compounds_used=tuple(used or (compound,)),
                         two_compound_satisfied=satisfied)


class RaceCraftTest(unittest.TestCase):
    def setUp(self):
        self.craft = RaceCraft()

    def adjust(self, steer=0.0, target=8.0, speed=8.0, cars=(), sit=None, state=None):
        return self.craft.adjust(steer, target, speed_mps=speed, opponents=cars, situation=sit, car_state=state)

    def test_no_traffic_passes_base_action_through(self):
        d = self.adjust(0.12, 6.5, cars=(OpponentReading(),) * 4)
        self.assertEqual((d.steering_rad, d.target_speed_mps, d.mode), (0.12, 6.5, "solo"))

    def test_reading_without_geometry_is_ignored(self):
        # Mirrors the starter's wire test: valid slot with only a range.
        self.assertEqual(parse_radar([OpponentReading(valid=True, range_m=15)]), [])

    def test_follows_a_slower_car_ahead(self):
        d = self.adjust(cars=[car(1.5, 0.0, closing=3.0)])
        self.assertLess(d.target_speed_mps, 5.0 + 0.5)
        self.assertIn("follow", d.notes)

    def test_emergency_brake_on_short_time_to_contact(self):
        d = self.adjust(cars=[car(1.0, 0.0, closing=4.0)])
        self.assertIn("emergency", d.notes)
        self.assertLessEqual(d.target_speed_mps, 4.0 * 0.9 + 1e-9)

    def test_tow_on_straight_in_the_wake(self):
        # 4 m ahead at 8 m/s ~ 0.43 s clear gap after car length, matched speed.
        d = self.adjust(cars=[car(4.0, 0.0, closing=0.0)])
        self.assertIn("tow", d.notes)
        self.assertGreater(d.target_speed_mps, 8.0)

    def test_no_tow_in_corners_and_lift_in_dirty_air(self):
        d = self.adjust(steer=0.2, cars=[car(4.0, 0.0, closing=0.0)])
        self.assertNotIn("tow", d.notes)
        self.assertIn("dirty-air", d.notes)
        self.assertLess(d.target_speed_mps, 8.0)

    def test_overtakes_on_the_side_away_from_the_leader(self):
        d = self.adjust(cars=[car(3.0, 0.1, closing=1.0)])  # Leader slightly left.
        self.assertIn("overtake", d.notes)
        self.assertLess(d.steering_rad, 0.0)  # Pull out right.
        # Side is sticky across ticks even if the leader drifts across.
        d2 = self.adjust(cars=[car(2.8, -0.05, closing=1.0)])
        self.assertLess(d2.steering_rad, 0.0)

    def test_gives_room_to_a_car_alongside(self):
        d = self.adjust(steer=0.0, cars=[car(0.0, 0.45)])  # Alongside on our left.
        self.assertIn("side-by-side", d.notes)
        self.assertLess(d.steering_rad, 0.0)

    def test_never_steers_harder_into_a_car_alongside(self):
        d = self.adjust(steer=0.04, cars=[car(0.0, 0.4)])
        self.assertLess(d.steering_rad, 0.04)

    def test_defends_from_a_closing_car_behind(self):
        d = self.adjust(cars=[car(-2.5, -0.3, closing=1.0)])
        self.assertIn("defend", d.notes)
        self.assertLess(d.steering_rad, 0.0)

    def test_moves_freely_when_no_stop_is_required(self):
        # GP1 telemetry: pit_status "not_required" silently disabled every lateral move.
        for status in ("not_required", "complete", "pending", ""):
            d = RaceCraft().adjust(0.0, 8.0, speed_mps=6.0, opponents=[car(3.0, 0.1, closing=1.0)],
                                   situation=situation(status=status))
            self.assertIn("overtake", d.notes, status)
        for status in ("approach", "entering", "serving", "exiting", "merging"):
            d = RaceCraft().adjust(0.0, 8.0, speed_mps=6.0, opponents=[car(3.0, 0.1, closing=1.0)],
                                   situation=situation(status=status))
            self.assertNotIn("overtake", d.notes, status)

    def test_passing_line_moves_over_and_comes_back(self):
        craft = RaceCraft(RaceCraftParams(pass_offset_m=0.45))
        slow = [car(2.0, 0.0, closing=0.5)]
        for _ in range(40):
            d = craft.adjust(0.0, 8.0, speed_mps=6.0, opponents=slow, situation=situation(status="not_required"))
        self.assertIn("passing-line", d.notes)
        self.assertAlmostEqual(abs(d.lateral_offset_m), 0.45)
        for _ in range(200):
            d = craft.adjust(0.0, 8.0, speed_mps=6.0, opponents=[], situation=situation(status="not_required"))
        self.assertEqual(d.lateral_offset_m, 0.0)
        side = RaceCraft(RaceCraftParams(pass_offset_m=0.45))
        for _ in range(40):
            d = side.adjust(0.0, 8.0, speed_mps=6.0, opponents=[car(0.0, 0.5)], situation=None)
        self.assertIn("make-room", d.notes)
        self.assertLess(d.lateral_offset_m, -0.4)  # Car on our left: move right.
        self.assertEqual(RaceCraft().adjust(0.0, 8.0, speed_mps=6.0, opponents=slow).lateral_offset_m, 0.0)

    def test_side_by_side_in_a_corner_holds_line_and_drops_back(self):
        craft = RaceCraft(RaceCraftParams(pass_offset_m=0.45))
        for _ in range(40):  # Alongside on a straight: move right, away from the car on our left.
            d = craft.adjust(0.0, 8.0, speed_mps=6.0, opponents=[car(0.1, 0.5, closing=1.0)], situation=None)
        held = d.lateral_offset_m
        self.assertLess(held, -0.4)
        for _ in range(20):  # Into a corner, still overlapping: no cutting back across.
            d = craft.adjust(0.18, 8.0, speed_mps=6.0, opponents=[car(0.1, 0.5, closing=1.0)], situation=None)
        self.assertIn("squeeze-yield", d.notes)
        self.assertLessEqual(d.lateral_offset_m, held + 1e-9)
        self.assertLessEqual(d.target_speed_mps, 5.0 - 0.6 + 1e-9)
        for _ in range(20):  # Clearly ahead of it now: free to rejoin the racing line.
            d = craft.adjust(0.18, 8.0, speed_mps=6.0, opponents=[car(-2.0, 0.5, closing=1.0)], situation=None)
        self.assertNotIn("squeeze-yield", d.notes)
        self.assertGreater(d.lateral_offset_m, held)

    def test_brakes_gently_with_a_car_close_behind(self):
        craft = RaceCraft(RaceCraftParams(planner_braking=10.0, follow_braking_mps2=6.0, behind_hold_ticks=3))
        self.assertEqual(craft.planner_braking, 10.0)
        craft.adjust(0.0, 8.0, speed_mps=7.0, opponents=[car(-2.0, -0.5, closing=1.0)], situation=None)
        self.assertEqual(craft.planner_braking, 6.0)
        for _ in range(3):  # Holds briefly after the car drops away, then back to normal.
            craft.adjust(0.0, 8.0, speed_mps=7.0, opponents=[], situation=None)
        self.assertEqual(craft.planner_braking, 10.0)
        far = RaceCraft(RaceCraftParams(planner_braking=10.0, follow_braking_mps2=6.0))
        far.adjust(0.0, 8.0, speed_mps=7.0, opponents=[car(-8.0, 0.0)], situation=None)
        self.assertEqual(far.planner_braking, 10.0)  # Too far back to matter.
        self.assertEqual(RaceCraft(RaceCraftParams(planner_braking=10.0)).planner_braking, 10.0)

    def test_slows_for_a_much_slower_car_slightly_off_our_line(self):
        slow = [car(2.5, -0.45, closing=4.5)]  # Back-marker 2.5 m ahead, off to one side, we close fast.
        plain = RaceCraft(RaceCraftParams()).adjust(0.0, 8.0, speed_mps=7.4, opponents=slow, situation=None)
        self.assertEqual(plain.target_speed_mps, 8.0)  # Old behaviour: not "in the way", no braking.
        careful = RaceCraft(RaceCraftParams(backmarker_band_m=0.8, stop_decel_mps2=5.0)).adjust(
            0.0, 8.0, speed_mps=7.4, opponents=slow, situation=None)
        # Stopping cap: relative speed <= sqrt(2 * 5 * (clear gap - margin)) on top of its speed.
        self.assertLess(careful.target_speed_mps, 7.4 - 4.5 + 3.0)
        far = RaceCraft(RaceCraftParams(backmarker_band_m=0.8, stop_decel_mps2=5.0)).adjust(
            0.0, 8.0, speed_mps=7.4, opponents=[car(2.5, -1.2, closing=4.5)], situation=None)
        self.assertEqual(far.target_speed_mps, 8.0)  # Clearly beside our line: no reason to brake.

    def test_never_parks_behind_a_stopped_car(self):
        craft = RaceCraft(RaceCraftParams(pass_offset_m=0.45, never_park=True, crawl_speed_mps=1.5,
                                          stop_decel_mps2=5.0, backmarker_band_m=1.0))
        for _ in range(101):  # Past the standing start.
            craft.adjust(0.0, 8.0, speed_mps=7.0, opponents=[], situation=None)
        stopped = [car(3.0, 0.1, closing=0.4)]  # Stopped car 3 m ahead on our line; we roll at 0.4 m/s.
        offsets = []
        for _ in range(30):
            d = craft.adjust(0.0, 8.0, speed_mps=0.4, opponents=stopped, situation=None)
            offsets.append(craft.offset_m)
            self.assertGreaterEqual(d.target_speed_mps, 0.5)  # Never asks to stop.
        self.assertLess(offsets[-1], -0.3)  # Moved to the open (right) side to go around.
        plain = RaceCraft(RaceCraftParams(pass_offset_m=0.45, stop_decel_mps2=5.0, backmarker_band_m=1.0))
        close = [car(1.0, 0.1, closing=0.4)]  # Without never_park, a stopped car close ahead parks us.
        self.assertLess(plain.adjust(0.0, 8.0, speed_mps=0.4, opponents=close, situation=None).target_speed_mps, 0.5)

    def test_holds_line_while_pitting(self):
        d = self.adjust(cars=[car(3.0, 0.1, closing=1.0)], sit=situation(requested=True))
        self.assertNotIn("overtake", d.notes)
        self.assertEqual(d.steering_rad, 0.0)

    def test_no_attacks_when_damaged(self):
        d = self.adjust(cars=[car(3.0, 0.1, closing=1.0)], state=CarState(damage_fraction=0.7))
        self.assertNotIn("overtake", d.notes)

    def test_grip_scaling_only_in_corners_when_enabled(self):
        craft = RaceCraft(RaceCraftParams(grip_speed_exponent=0.5))
        corner = craft.adjust(0.2, 8.0, speed_mps=8.0, opponents=(), situation=situation(grip=0.64))
        straight = craft.adjust(0.0, 8.0, speed_mps=8.0, opponents=(), situation=situation(grip=0.64))
        self.assertAlmostEqual(corner.target_speed_mps, 8.0 * 0.8)
        self.assertEqual(straight.target_speed_mps, 8.0)

    def test_steering_is_clipped_and_speed_nonnegative(self):
        d = self.adjust(steer=1.5, target=-3.0, cars=[car(0.5, 0.0, closing=9.0)])
        self.assertLessEqual(abs(d.steering_rad), 0.4)
        self.assertGreaterEqual(d.target_speed_mps, 0.0)

    def test_speed_scale_and_cap_apply_solo(self):
        craft = RaceCraft(RaceCraftParams(speed_scale=1.2, speed_cap_mps=9.0))
        self.assertAlmostEqual(craft.adjust(0.0, 7.0, speed_mps=7.0).target_speed_mps, 8.4)
        self.assertAlmostEqual(craft.adjust(0.0, 8.0, speed_mps=8.0).target_speed_mps, 9.0)

    def test_params_round_trip_and_reject_unknown_keys(self):
        params = RaceCraftParams.from_dict({"tow_speed_bonus_mps": 1, "overtake": 0})
        self.assertEqual((params.tow_speed_bonus_mps, params.overtake), (1.0, False))
        with self.assertRaises(ValueError):
            RaceCraftParams.from_dict({"tow_bonus": 1})


class PitPlannerTest(unittest.TestCase):
    RACE = {"total_laps": 10, "pit_window_start_lap": 2, "pit_window_end_lap": 9,
            "track_length_m": 400.0, "track_degradation": 1.0, "mandatory_two_compounds": True,
            "available_compounds": ["soft", "medium", "hard"]}

    def setUp(self):
        self.planner = PitPlanner()
        self.planner.start(self.RACE)

    def obs(self, sit, wear=0.1):
        return Observation(FRAME, 6.0, 10, "race", wear, situation=sit,
                           car_state=CarState(0.0, wear, 0, sit.tyre_compound))

    def test_no_pit_without_race_situation(self):
        self.assertEqual(self.planner.decide(Observation(FRAME, 6.0, 0, "official")), (False, None))

    def test_waits_on_fresh_tyres_early_in_window(self):
        self.assertEqual(self.planner.decide(self.obs(situation(lap=3))), (False, None))

    def test_early_stop_pits_as_soon_as_the_window_opens(self):
        early = PitPlanner(StrategyParams(early_stop=True))
        early.start(self.RACE)
        pit, compound = early.decide(self.obs(situation(lap=2, compound="medium")))
        self.assertTrue(pit)
        self.assertNotEqual(compound, "medium")  # Second compound, as the rules require.
        self.assertEqual(early.last_reason, "early")

    def test_forces_stop_at_deadline_on_a_new_compound(self):
        pit, compound = self.planner.decide(self.obs(situation(lap=8, compound="medium")))
        self.assertTrue(pit)
        self.assertNotEqual(compound, "medium")
        self.assertEqual(self.planner.last_reason, "deadline")

    def test_latches_request_and_compound_until_served(self):
        first = self.planner.decide(self.obs(situation(lap=8)))
        again = self.planner.decide(self.obs(situation(lap=8, requested=True, status="approach")))
        self.assertEqual(first, again)
        done = self.planner.decide(self.obs(situation(lap=9, served=True, compound=first[1],
                                                      used=("medium", first[1]), satisfied=True)))
        self.assertEqual(done, (False, None))

    def test_pits_early_when_tyres_near_the_cliff(self):
        pit, compound = self.planner.decide(self.obs(situation(lap=4, compound="soft"), wear=0.65))
        self.assertTrue(pit)
        self.assertIn(compound, ("medium", "hard"))
        self.assertEqual(self.planner.last_reason, "wear")

    def test_starting_tyre_matches_default_strategy(self):
        from participants.tyre_strategy import choose_starting_tyre
        self.assertEqual(PitPlanner().start(self.RACE), choose_starting_tyre(self.RACE))

    def test_guaranteed_single_stop_across_race_configs(self):
        """Simulated races: the stop is always served once, on a second compound."""
        for total, (start, end), wear_per_lap, start_tyre, params in itertools.product(
                (3, 4, 6, 10), ((2, None), (1, 2), (2, 3), (3, None)), (0.0, 0.05, 0.15, 0.3),
                ("soft", "medium", "hard"),
                (StrategyParams(), StrategyParams(deadline_margin_laps=0), StrategyParams(undercut=True))):
            end = min(end or total - 1, total)
            if start > end:
                continue
            with self.subTest(total=total, window=(start, end), wear=wear_per_lap, tyre=start_tyre):
                stops, used = self.run_race(total, start, end, wear_per_lap, start_tyre, params)
                self.assertEqual(stops, 1)
                self.assertGreaterEqual(len(set(used)), 2)

    def run_race(self, total, start, end, wear_per_lap, tyre, params, ticks_per_lap=40):
        planner = PitPlanner(params)
        planner.start({**self.RACE, "total_laps": total, "pit_window_start_lap": start,
                       "pit_window_end_lap": end})
        used, stops, wear, queued, served = [tyre], 0, 0.0, None, False
        for lap in range(1, total + 1):
            for tick in range(ticks_per_lap):
                open_ = start <= lap <= end
                sit = situation(lap=lap, total=total, open_=open_, requested=queued is not None,
                                served=served, compound=tyre, used=tuple(used),
                                satisfied=len(set(used)) >= 2, status="approach" if queued else "pending")
                pit, compound = planner.decide(self.obs(sit, wear), stuck_in_traffic=True)
                if pit and queued is None:
                    queued = compound
                wear = min(1.0, wear + wear_per_lap / ticks_per_lap)
            # Pit entry sits at the end of the lap; stops are served only inside the window.
            if queued is not None and start <= lap <= end:
                stops, tyre, wear, served, queued = stops + 1, queued, 0.0, True, None
                used.append(tyre)
        return stops, used


class CameraPlannerFallbackTest(unittest.TestCase):
    def test_no_checkpoint_uses_the_camera_planner(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from participants.race_driver import CameraPlannerBase
        for weights in (None, "empty"):
            with TemporaryDirectory() as d:
                driver = RaceDriver()
                driver.load(None if weights is None else Path(d))
                self.assertIsInstance(driver.base, CameraPlannerBase)
                self.assertIn(driver.choose_starting_tyre(PitPlannerTest.RACE), ("soft", "medium", "hard"))
                for frame in (np.zeros((240, 320, 3), np.uint8), np.full((240, 320, 3), 120, np.uint8),
                              np.zeros((16, 16, 3), np.uint8)):
                    action = driver.drive(Observation(frame, 3.0, 0, "preflight"))
                    self.assertTrue(np.isfinite(action.steering_rad) and action.target_speed_mps >= 0)
                self.assertNotIn("base_error", driver.last_info)

    def test_planner_gives_up_then_car_creeps_toward_the_road(self):
        from participants.race_driver import CameraPlannerBase, UNSTICK_SPEED_MPS
        base = CameraPlannerBase()
        base._planner.drive = lambda obs: Action(0.0, 0.0)  # Planner sees no road line.
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[:] = (60, 140, 60)                      # Grass...
        frame[120:, 200:] = (100, 100, 100)           # ...road only on the right.
        action = base.drive(Observation(frame, 0.0, 10, "race"))
        self.assertEqual(action.target_speed_mps, UNSTICK_SPEED_MPS)
        self.assertLess(action.steering_rad, 0.0)     # Negative = steer right.
        self.assertEqual(base.drive(Observation(frame, 0.0, 0, "preflight")).target_speed_mps, 0.0)
        grass = np.full((240, 320, 3), (60, 140, 60), np.uint8)
        self.assertEqual(base.drive(Observation(grass, 0.0, 10, "race")).target_speed_mps, 0.0)

    def test_lateral_offset_steers_toward_its_side(self):
        from participants import cv_planner
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[:] = (90, 140, 200)
        frame[120:] = (60, 140, 60)
        frame[120:, 60:260] = (100, 100, 100)  # Straight road ahead, centred.
        obs = Observation(frame, 4.0, 1, "race")
        try:
            steers = {}
            for offset in (-0.4, 0.0, 0.4):
                cv_planner._LATERAL_OFFSET = offset
                steers[offset] = cv_planner.Driver().drive(obs).steering_rad
        finally:
            cv_planner._LATERAL_OFFSET = 0.0
        self.assertGreater(steers[0.4], steers[0.0])   # + offset = aim left = steer left.
        self.assertLess(steers[-0.4], steers[0.0])

    def test_planner_limits_come_from_race_params(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from participants import cv_planner
        with TemporaryDirectory() as d:
            RaceDriver().load(Path(d))
            self.assertEqual((cv_planner._MAX_SPEED, cv_planner._LATERAL_ACCEL), (6.8, 4.2))
            self.assertEqual((cv_planner._BRAKING, cv_planner._REACTION_S), (3.4, 0.25))
            Path(d, "race-params.json").write_text(json.dumps({"planner_max_speed_mps": 7.4, "planner_braking": 6.0}))
            RaceDriver().load(Path(d))
            self.assertEqual((cv_planner._MAX_SPEED, cv_planner._BRAKING), (7.4, 6.0))
            Path(d, "race-params.json").unlink()
            RaceDriver().load(Path(d))
            self.assertEqual((cv_planner._MAX_SPEED, cv_planner._BRAKING), (6.8, 3.4))

    def test_race_params_load_alongside_the_planner(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            Path(d, "race-params.json").write_text(json.dumps({"speed_scale": 0.9}))
            driver = RaceDriver()
            driver.load(Path(d))
            self.assertEqual(driver.craft.params.speed_scale, 0.9)


class RaceDriverTest(unittest.TestCase):
    def make(self, base_drive):
        driver = RaceDriver()
        driver.base.drive = base_drive
        driver.base.choose_starting_tyre = lambda info: "medium"
        driver.choose_starting_tyre(PitPlannerTest.RACE)
        return driver

    def test_passes_through_solo_and_returns_an_action(self):
        driver = self.make(lambda obs: Action(0.1, 7.0))
        action = driver.drive(Observation(FRAME, 7.0, 0, "official"))
        self.assertEqual((action.steering_rad, action.target_speed_mps, action.pit_request), (0.1, 7.0, False))

    def test_base_policy_crash_keeps_the_car_moving(self):
        calls = iter([Action(0.05, 6.0)])
        driver = self.make(lambda obs: next(calls))
        driver.drive(Observation(FRAME, 6.0, 0, "race"))
        action = driver.drive(Observation(FRAME, 6.0, 1, "race"))
        self.assertAlmostEqual(action.target_speed_mps, 4.2)
        self.assertIn("base_error", driver.last_info)

    def test_time_trial_never_pits(self):
        # GP1 practice: a 1-lap session with pit_status "not_required" still forced a stop.
        for total in (1, 2, 10):
            for lap in range(1, total + 1):
                for used, satisfied in (((("soft",)), False), (("soft", "medium"), True)):
                    sit = situation(lap, total, status="not_required", compound="soft", used=used,
                                    satisfied=satisfied, requested=False)
                    driver = RaceDriver()
                    driver.choose_starting_tyre(PitPlannerTest.RACE)
                    action = driver.drive(Observation(FRAME, 5.0, lap, "practice", situation=sit))
                    self.assertFalse(action.pit_request, (total, lap, used))
                    self.assertEqual(driver._emergency_pit(Observation(FRAME, 5.0, 0, "practice", situation=sit)),
                                     (False, None))

    def test_stall_watchdog_never_lets_the_car_sit_still(self):
        # A car below 0.25 m/s for 20 s is retired. Base policy asks for a stop (blind / blocked).
        driver = self.make(lambda obs: Action(0.0, 0.0))
        speeds = []
        driver.drive(Observation(FRAME, 0.0, 0, "race"))  # Standing start: no push before we move.
        driver.drive(Observation(FRAME, 3.0, 1, "race"))
        for tick in range(2, 120):
            speeds.append(driver.drive(Observation(FRAME, 0.1, tick, "race")).target_speed_mps)
        self.assertEqual(speeds[0], 0.0)                 # Brief stops are allowed...
        self.assertTrue(all(v >= 8.0 for v in speeds[25:]))  # ...but after ~1 s we push hard (gravel).
        self.assertEqual(driver.stall_pushes, 1)
        fresh = self.make(lambda obs: Action(0.0, 0.0))
        for tick in range(40):  # Never moved yet (grid): the watchdog stays out of the way.
            self.assertEqual(fresh.drive(Observation(FRAME, 0.0, tick, "race")).target_speed_mps, 0.0)

    def test_corners_slower_as_track_limit_strikes_build_up(self):
        from participants import cv_planner
        driver = self.make(lambda obs: Action(0.0, 7.0))
        base = driver.craft.params.planner_lateral_accel
        seen = []
        for strikes in (0, 2, 3, 4, 7):
            driver.drive(Observation(FRAME, 7.0, 5, "race", car_state=CarState(0.0, 0.1, strikes, "medium")))
            seen.append(cv_planner._LATERAL_ACCEL)
        self.assertEqual(seen[0], base)
        self.assertTrue(all(a > b for a, b in zip(seen, seen[1:4])))  # Strictly more careful per strike.
        self.assertEqual(seen[3], seen[4])                           # 4 or more: most careful.

    def test_steering_speed_cap(self):
        import math
        driver = RaceDriver()
        self.assertEqual(driver._steer_speed_cap(0.19, 6.0), 6.0)  # Off by default.
        driver.craft.params.steer_lateral_limit = 8.0
        cap = driver._steer_speed_cap(0.19, 8.0)
        self.assertAlmostEqual(cap, math.sqrt(8.0 * 0.33 / math.tan(0.19)))
        self.assertLess(cap, 5.34)                                  # GP1 corner exit was 5.34 m/s.
        self.assertEqual(driver._steer_speed_cap(-0.19, 8.0), cap)  # Symmetric.
        self.assertEqual(driver._steer_speed_cap(0.01, 8.0), 8.0)   # Straights untouched.
        self.assertEqual(driver._steer_speed_cap(0.4, 3.0), max(1.5, min(3.0, math.sqrt(8 * 0.33 / math.tan(0.4)))))
        self.assertEqual(driver._steer_speed_cap(0.19, 2.0), 2.0)   # Never raises speed.
        driver.craft.params.steer_cap_min_rad = 0.08
        self.assertEqual(driver._steer_speed_cap(0.06, 8.0), 8.0)   # Straight-line wiggle: ignored.
        self.assertLess(driver._steer_speed_cap(0.19, 8.0), 5.0)    # GP1 corner exit: still capped.

    def test_planner_crash_still_serves_the_stop(self):
        driver = self.make(lambda obs: Action(0.0, 7.0))
        driver.planner.decide = lambda *a, **k: 1 / 0
        sit = situation(lap=2, compound="soft", used=("soft",))
        action = driver.drive(Observation(FRAME, 7.0, 0, "race", 0.2, situation=sit))
        self.assertTrue(action.pit_request)
        self.assertNotEqual(action.pit_compound, "soft")

    def test_overrides_base_pit_requests_after_the_stop(self):
        driver = self.make(lambda obs: Action(0.0, 7.0, True, "soft"))
        sit = situation(lap=6, served=True, used=("medium", "hard"), compound="hard", satisfied=True)
        action = driver.drive(Observation(FRAME, 7.0, 0, "race", 0.9, situation=sit))
        self.assertFalse(action.pit_request)



def cv_side():
    from participants import cv_planner
    return cv_planner._ZONE_SIDE[0]


class PitLaneMergeTest(unittest.TestCase):
    """Official Spa practice: where the pit lane runs beside the straight the camera saw one wide
    grey road and the car drifted 2.3 m into the pit lane every lap (a track-limit strike)."""

    @staticmethod
    def frame(*roads):
        from participants import cv_planner as cv
        rows, cols, visible = cv._ground_pixels(240, 320)
        img = np.zeros((240, 320, 3), np.uint8)
        img[:] = (40, 120, 40)                      # Grass.
        img[:110] = (120, 170, 220)                 # Sky.
        lateral = cv._LATERAL[None, :].repeat(len(cv._DISTANCES), 0)
        on = np.zeros_like(lateral, bool)
        for lo, hi in roads:
            on |= (lateral >= lo) & (lateral <= hi)
        on &= visible
        img[rows[:, None].repeat(lateral.shape[1], 1)[on], cols[on]] = (100, 100, 100)
        return img

    def test_keeps_to_the_track_when_the_pit_lane_merges_alongside(self):
        from participants import cv_planner as cv
        cv.reset_road_memory()
        for _ in range(80):  # Normal straight: learn the usual width.
            x, y = cv._centerline(self.frame((-0.55, 0.55)))
        self.assertLess(abs(y[:8]).max(), 0.1)
        x, y = cv._centerline(self.frame((-0.55, 2.8)))  # Outside a known zone: old behaviour.
        self.assertGreater(abs(y[:8]).max(), 0.4)
        cv._ZONE_SIDE[0] = -1  # In the zone, pit lane on the left: keep to the right edge.
        try:
            x, y = cv._centerline(self.frame((-0.55, 2.8)))
        finally:
            cv._ZONE_SIDE[0] = 0
        self.assertGreater(len(y), 4)
        self.assertLess(abs(y[:8]).max(), 0.25)          # Old code aimed 0.55 m or more into the pit lane.

    def test_odometer_finds_the_pit_lane_zone_each_lap(self):
        from participants.racecraft import RaceCraftParams
        driver = RaceDriverTest.make(RaceDriverTest(), lambda obs: Action(0.0, 8.0))
        driver.craft.params = RaceCraftParams.from_dict({"pit_lane_zones": [[135, 195, 1]]})
        zones = []
        for tick in range(400):  # 8 m/s for 20 s = 160 m per lap-block; the lap counter resets it.
            lap = 1 + tick // 100
            driver.drive(Observation(FRAME, 8.0, tick, "race", situation=situation(lap=lap)))
            zones.append(cv_side())
        # Each "lap" here is 100 ticks = 40 m driven after the first tick, so never reaches 135 m...
        self.assertEqual(set(zones), {0})
        driver2 = RaceDriverTest.make(RaceDriverTest(), lambda obs: Action(0.0, 8.0))
        driver2.craft.params = RaceCraftParams.from_dict({"pit_lane_zones": [[135, 195, 1]], "lap_length_m": 300})
        seen = []
        for tick in range(1600):  # No lap counter: wrap every 300 m.
            driver2.drive(Observation(FRAME, 8.0, tick, "practice"))
            seen.append(cv_side())
        inside = [i for i, z in enumerate(seen) if z == 1]
        # 135 m at 0.4 m/tick -> tick ~339; zone again one lap (750 ticks) later.
        self.assertTrue(330 <= inside[0] <= 345, inside[0])
        self.assertTrue(any(1080 <= i <= 1095 for i in inside))

class LatencySafetyTest(unittest.TestCase):
    """GP3 Q2 retired on one late reply. Nothing slow may happen for the first time mid-race."""

    @staticmethod
    def road_frame():
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[:] = (90, 140, 200)
        frame[120:] = (40, 120, 40)
        rows, cols = np.mgrid[120:240, 0:320]
        frame[120:][np.abs(cols - 160) < 20 + (rows - 120) * 1.1] = (96, 96, 96)
        return frame

    def test_load_warms_up_then_leaves_no_trace(self):
        import gc
        import sys

        from participants import cv_planner

        driver = RaceDriver()
        driver.load(None)
        self.assertEqual((driver.stall_pushes, driver._still_ticks, driver._has_moved), (0, 0, False))
        self.assertEqual(driver.last_info, {})
        self.assertEqual(cv_planner._LATERAL_ACCEL, driver.craft.params.planner_lateral_accel)
        self.assertEqual(cv_planner._LATERAL_OFFSET, 0.0)
        self.assertGreater(gc.get_freeze_count(), 0)

        before = set(sys.modules)
        road, grass = self.road_frame(), np.zeros((240, 320, 3), np.uint8)
        grass[:] = (40, 120, 40)
        for tick in range(120):
            frame, speed = (grass, 0.0) if 40 <= tick < 70 else (road, 6.0)
            driver.drive(Observation(frame, speed, tick, "race", situation=situation(), opponents=(car(3.0, 0.1, 1.0),),
                                     car_state=CarState(track_limit_strikes=tick % 5)))
        self.assertEqual(sorted(set(sys.modules) - before), [], "modules imported mid-race")


class PlannerHorizonTest(unittest.TestCase):
    def test_horizon_and_margin_come_from_race_params(self):
        import json
        import tempfile
        from pathlib import Path

        from participants import cv_planner

        with tempfile.TemporaryDirectory() as d:
            Path(d, "race-params.json").write_text(json.dumps(
                {"planner_horizon_speed_mps": 2.5, "planner_end_margin_m": 0.3, "planner_reaction_s": 0.05}))
            driver = RaceDriver()
            driver.load(Path(d))
        self.assertEqual((cv_planner._HORIZON_SPEED, cv_planner._END_MARGIN, cv_planner._REACTION_S), (2.5, 0.3, 0.05))

    def test_defaults_keep_the_old_planner(self):
        params = RaceCraftParams()
        self.assertEqual((params.planner_horizon_speed_mps, params.planner_end_margin_m), (1.6, 0.6))


if __name__ == "__main__":
    unittest.main()
