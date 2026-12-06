"""Camera geometry and speed planning for the official solo time trial."""

from functools import lru_cache
import math

import numpy as np

from simulation.grand_prix.policy import Action, Observation


_DISTANCES = np.arange(1.0, 10.25, 0.25)
_LATERAL = np.linspace(-7.0, 7.0, 561)
_HALF_WIDTH = 1.1
_MAX_SPEED = 6.8
_LATERAL_ACCEL = 4.2
_BRAKING = 3.4
_REACTION_S = 0.25
_HORIZON_SPEED = 1.6  # Speed assumed where the traced road ends before the look-ahead (blind corner).
_END_MARGIN = 0.6
_LATERAL_OFFSET = 0.0  # Shift of the followed line, metres (+ left). Set by race-craft.
# Keep an offset line this far inside the visible road edge (car half-width 0.155 m + margin).
_EDGE_KEEP_M = 0.15  # Camera reads the road ~25% narrow (kerbs); a strike needs all wheels out.
_ROAD_HALF = []  # Half-widths of the road seen in the last frame (strips with both edges in view).
# Usual visible half-width of the track, learned while driving. When the grey area suddenly gets
# much wider (the pit lane running alongside the straight), keep to the edge that stayed put
# instead of steering for the middle of both roads. Official Spa practice: drifted 2.3 m into
# the pit lane on the main straight every lap (track-limit strike each time).
_TYPICAL_HALF = [0.6]
_WIDE_FACTOR = 1.7
# Merge handling runs only inside a known pit-lane zone (race-params pit_lane_zones), where the
# driver sets _ZONE_SIDE from its lap odometer. Camera-only detection (the factors below) was not
# reliable: it missed gradual merges or fired in corners. Set them below 99 to experiment.
_ZONE_SIDE = [0]    # +1: keep to the left edge (pit lane on the right), -1: keep right, 0: no zone.
_ZONE_FACTOR = 1.1  # Inside a zone, road this much wider than usual is the pit lane merging.
_OPEN_FACTOR = 99.0
_OPEN_FACTOR_STRAIGHT = 99.0
_STRAIGHT_STEER_RAD = 0.04
_STRAIGHT_TICKS = 10
_MERGE_STRIPS = 12  # Judge merges on the near road only (1-4 m); far strips are noisy.
_straight = [0]  # Consecutive ticks with near-zero steering.
_EDGES = {}  # Strip index -> (right, left) road edges in the last normal-width frame.
_MERGE_SIDE = [0]  # Edge followed through a merge: +1 left edge, -1 right edge, 0 none. Kept while it lasts.
_EDGE_REACH = 10.0  # Track centre this many usual (camera) half-widths in from a lone visible edge.
_WIDTH_LOG = []     # Recent per-frame median half-widths (near strips with both edges in view).
_WIDTH_LOG_MAX = 600  # ~30 s at 20 Hz.
_WIDTH_MIN_FRAMES = 60  # Merge handling stays off until the usual width is known.
_WIDTH_PERCENTILE = 35  # Merges and corners read wide; a low percentile ignores them.


@lru_cache(maxsize=4)
def _ground_pixels(height: int, width: int, hfov_deg=100, pitch_deg=8, camera_height=0.20,
                   camera_forward=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    focal = width / (2 * math.tan(math.radians(hfov_deg / 2)))
    pitch = math.radians(pitch_deg)
    distance = _DISTANCES - camera_forward
    depth = distance * math.cos(pitch) + camera_height * math.sin(pitch)
    rows = height / 2 + focal * (camera_height * math.cos(pitch) - distance * math.sin(pitch)) / depth
    cols = width / 2 - focal * _LATERAL[None, :] / depth[:, None]
    visible = (cols >= 0) & (cols < width) & (rows[:, None] >= 0) & (rows[:, None] < height)
    return np.clip(rows.astype(int), 0, height - 1), np.clip(cols.astype(int), 0, width - 1), visible


def _centerline(frame: np.ndarray, calibration=()) -> tuple[np.ndarray, np.ndarray]:
    rows, cols, visible = _ground_pixels(*frame.shape[:2], *calibration)
    samples = frame[rows[:, None], cols].astype(np.int16)
    red, green, blue = samples.transpose(2, 0, 1)
    road = visible & (np.abs(red - green) <= 23) & (np.abs(blue - green) <= 26)
    road &= (green >= 14) & (green <= 245)

    centers = []
    previous = 0.0
    del _ROAD_HALF[:]
    merged = False
    if _ZONE_SIDE[0]:
        _MERGE_SIDE[0] = _ZONE_SIDE[0]
    frame_halves = []
    known = len(_WIDTH_LOG) >= _WIDTH_MIN_FRAMES
    for strip, in_view in zip(road, visible):
        edges = np.flatnonzero(np.diff(strip, prepend=False, append=False))
        gaps = edges[2::2] - edges[1:-1:2]
        join = np.flatnonzero(gaps <= 5)
        edges = np.delete(edges, np.ravel(np.column_stack((2 * join + 1, 2 * join + 2))))
        lows = _LATERAL[edges[::2]]
        highs = _LATERAL[edges[1::2] - 1]
        broad = highs - lows >= 0.35
        lows, highs = lows[broad], highs[broad]
        if not len(lows):
            break
        gap = np.maximum(lows - previous, previous - highs)
        index = np.argmin(gap + 0.15 * np.abs((lows + highs) / 2 - previous))
        if gap[index] > 0.4:
            break
        low, high = lows[index], highs[index]
        first, last = _LATERAL[in_view][[0, -1]]
        reach = min(_HALF_WIDTH, _EDGE_REACH * _TYPICAL_HALF[0]) if known else _HALF_WIDTH  # Edge to centre.
        if low == first and high == last:
            minimum_center = high - reach
            maximum_center = low + reach
            center = (np.clip(previous, minimum_center, maximum_center)
                      if minimum_center <= maximum_center else previous)
        elif low == first:
            center = high - (_TYPICAL_HALF[0] if _MERGE_SIDE[0] > 0 else reach)  # Merge: follow the kept edge.
        elif high == last:
            center = low + (_TYPICAL_HALF[0] if _MERGE_SIDE[0] < 0 else reach)
        else:
            half = (high - low) / 2
            typical = _TYPICAL_HALF[0]
            last_edges = _EDGES.get(len(centers))
            factor = (_ZONE_FACTOR if _ZONE_SIDE[0] else
                      _OPEN_FACTOR_STRAIGHT if _straight[0] >= _STRAIGHT_TICKS else _OPEN_FACTOR)
            if known and len(centers) < _MERGE_STRIPS and half > factor * typical:
                # Far wider than usual: another road (the pit lane) has merged alongside. Follow the
                # edge that stayed put; it moves correctly with the car, unlike a held centre.
                merged = True
                if not _MERGE_SIDE[0]:
                    if last_edges is not None:
                        _MERGE_SIDE[0] = 1 if abs(high - last_edges[1]) <= abs(low - last_edges[0]) else -1
                    else:
                        _MERGE_SIDE[0] = 1 if abs(high - typical - previous) <= abs(low + typical - previous) else -1
                center = high - typical if _MERGE_SIDE[0] > 0 else low + typical
            else:
                _EDGES[len(centers)] = (low, high)
                center = (low + high) / 2
                if len(centers) < 12:
                    frame_halves.append(half)
            _ROAD_HALF.append((float(_DISTANCES[len(centers)]), min((high - low) / 2, _WIDE_FACTOR * _TYPICAL_HALF[0])))
        if centers and abs(center - previous) > 0.65:
            break
        centers.append(center)
        previous = center
    if not merged and not _ZONE_SIDE[0]:
        _MERGE_SIDE[0] = 0
    if frame_halves:
        _WIDTH_LOG.append(float(np.median(frame_halves)))
        if len(_WIDTH_LOG) > _WIDTH_LOG_MAX:
            del _WIDTH_LOG[0]
        if len(_WIDTH_LOG) % 10 == 0 or len(_WIDTH_LOG) < _WIDTH_MIN_FRAMES:
            _TYPICAL_HALF[0] = float(np.percentile(_WIDTH_LOG, _WIDTH_PERCENTILE))
    return _DISTANCES[:len(centers)], np.asarray(centers)


def _target_speed(x: np.ndarray, y: np.ndarray, current_speed: float) -> float:
    # Curvature from triples of projected centers spaced one metre apart.
    dx = np.diff(x[::4])
    dy = np.diff(y[::4])
    lengths = np.hypot(dx, dy)
    headings = np.arctan2(dy, dx)
    curvature = np.abs(np.diff(headings)) / ((lengths[:-1] + lengths[1:]) / 2)
    limits = np.sqrt(_LATERAL_ACCEL / np.maximum(curvature, 1e-4))
    distance = np.r_[x[::4][1:-1], x[-1]]
    limits = np.r_[limits, _HORIZON_SPEED if x[-1] < _DISTANCES[-1] else _MAX_SPEED]
    available = np.maximum(0.0, distance - max(0.0, current_speed) * _REACTION_S - _END_MARGIN)
    return float(min(_MAX_SPEED, np.min(np.sqrt(limits**2 + 2 * _BRAKING * available))))


def reset_road_memory() -> None:
    """Forget the learned road width and merge state (new session, new track)."""
    del _WIDTH_LOG[:]
    _EDGES.clear()
    _straight[0] = 0
    _MERGE_SIDE[0] = 0
    _TYPICAL_HALF[0] = 0.6


def _safe_offset(forward: float) -> float:
    """Race-craft's line offset, clamped to stay inside the narrowest road seen up to the aim point."""
    if not _LATERAL_OFFSET:
        return 0.0
    near = [half for distance, half in _ROAD_HALF if distance <= forward + 1.0]
    if len(near) < 2:
        return _LATERAL_OFFSET
    room = max(0.0, min(near) - _EDGE_KEEP_M)
    return float(np.clip(_LATERAL_OFFSET, -room, room))


class Driver:
    camera_calibration = ()

    def drive(self, observation: Observation) -> Action:
        x, y = _centerline(observation.frame, self.camera_calibration)
        if not len(x):
            return Action(0.0, 0.0)
        lookahead = np.clip(0.90 + 0.16 * observation.speed_mps, 1.0, 1.75)
        forward = min(lookahead, x[-1])
        lateral = float(np.interp(forward, x, y)) + _safe_offset(forward)  # Aim left of centre for + offset.
        curvature = 2 * lateral / (forward**2 + lateral**2)
        steer = float(np.clip(math.atan(0.33 * curvature), -0.4, 0.4))
        _straight[0] = _straight[0] + 1 if abs(steer) < _STRAIGHT_STEER_RAD else 0
        local_limit = math.sqrt(_LATERAL_ACCEL / max(abs(curvature), 1e-4))
        speed = min(local_limit, _target_speed(x, y, observation.speed_mps))
        return Action(steer, speed)


drive = Driver().drive
