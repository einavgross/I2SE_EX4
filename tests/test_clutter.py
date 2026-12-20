"""Clutter beyond the limit lines (the races of 2026-12-20: chair wheels, shoes, boxes, floor
marks, other loops of the track) must not be followed.
Run: python -m pytest -q tests/test_clutter.py
"""
import json
import math

import cv2
import numpy as np

from car import protocol as P
from run_car import real_lane_follower
from sim import CarParams, RCSim, Track
from sim.camera import CameraParams
from sim.track import TRACKS_DIR

F = P.VIDEO_FPS
PINK = [180, 120, 230]          # BGR, like the real mat


def _cluttered(gaps=True, seed=0):
    """The realistic track, plus: decoy dashed lines 6 cm beyond both limits (another loop),
    dark blobs and sticks all over the floor (wheels, shoes, chair legs), and 3 x 40 cm
    gaps in the car's own dashed line (where a decoy is the nearest dashed line)."""
    cfg = json.load(open(TRACKS_DIR / "default.json"))
    t = Track({**cfg, "lane_width_cm": 18, "mat_color": PINK, "guide_dash_cm": [3, 3]})
    img, s = t.image.copy(), t.ppcm
    for off in (-15.0, 15.0):
        line = t.center + off * t.right
        for k in range(0, len(line) - 8, 12):          # 3 cm dash every 6 cm
            cv2.line(img, tuple(np.round(line[k] * s).astype(int)),
                     tuple(np.round(line[k + 6] * s).astype(int)), (25, 25, 25), int(s))
    if gaps:
        n = len(t.center)
        for g0 in (int(0.2 * n), int(0.5 * n), int(0.8 * n)):
            cv2.polylines(img, [np.round(t.center[g0:g0 + 80] * s).astype(np.int32)], False, PINK, int(2.4 * s))
    rng = np.random.default_rng(seed)
    H, W = img.shape[:2]
    m = int(t.margin * s)
    for _ in range(400):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        if m < x < W - m and m < y < H - m:
            continue
        if rng.random() < 0.6:
            cv2.ellipse(img, (x, y), (int(rng.uniform(1, 3) * s), int(rng.uniform(0.5, 1.2) * s)),
                        float(rng.uniform(0, 180)), 0, 360, (20, 20, 20), -1)
        else:
            a, L = rng.uniform(0, np.pi), rng.uniform(8, 25) * s
            cv2.line(img, (x, y), (int(x + L * np.cos(a)), int(y + L * np.sin(a))), (30, 30, 30), int(s))
    t.image = img
    cam = CameraParams(width=640, height=360, hfov_deg=120, height_cm=6, pitch_deg=-1.5,
                       forward_cm=6, blur=3, noise_std=3)
    return RCSim(t, car=CarParams(max_speed_cms=200, latency_s=0.25), camera=cam, fps=F)


def _aim_off_lane(s, ctl):
    """cm from the lane's center line to the point the car steers at."""
    c, h = s.car, s.car.heading
    fx, fy = ctl.target
    x = c.x + fx * math.cos(h) - fy * math.sin(h)
    y = c.y + fx * math.sin(h) + fy * math.cos(h)
    return float(np.min(np.hypot(s.track.center[:, 0] - x, s.track.center[:, 1] - y)))


def test_clutter_and_other_loops_are_not_followed():
    s = _cluttered()
    frame = s.reset()
    ctl = real_lane_follower(640, 360, F)
    ctl.max_speed, ctl.min_speed = 25, 20
    follow = decoy = 0
    for _ in range(30 * F):
        wheel, speed = ctl(frame)
        if ctl.state == "FOLLOW":
            follow += 1
            decoy += _aim_off_lane(s, ctl) > 9          # aiming beyond a limit line
        frame, info = s.step(wheel, speed)
        assert speed > 0
    assert info["off_track_events"] == 0 and info["laps"] + info["progress"] > 2
    # Without the filters the car aimed at a decoy in ~60 % of these frames (measured).
    assert decoy < 0.15 * follow


def test_a_dash_seen_only_across_a_limit_line_does_not_start_the_line():
    s = _cluttered(gaps=False)
    frame = s.reset()
    ctl = real_lane_follower(640, 360, F)
    ctl(frame)
    assert ctl.state == "FOLLOW" and abs(ctl.path[0][1]) < 5
    # The decoy 6 cm beyond the right limit: crossing to it crosses the right wall.
    right = ctl.walls["right"]
    assert right is not None
    beyond = right[len(right) // 2] + np.array([0.0, 6.0])
    assert ctl._crosses_wall((0.0, 0.0), beyond)
    assert not ctl._crosses_wall((0.0, 0.0), ctl.path[0])


def test_nothing_is_followed_off_the_mat():
    """Car on the bare floor among chair legs and shoes: no dash is taken from there."""
    s = _cluttered(gaps=False)
    t = s.track
    m = t.margin
    frame = s.reset((m * 0.4, m * 0.4, 0.3))            # a corner of the floor, facing along it
    ctl = real_lane_follower(640, 360, F)
    ctl(frame)
    assert ctl.mat is not None and not ctl.mat[0].any()
    assert ctl.path is None and len(ctl.dashes) == 0


def test_window_shrinks_when_turning():
    s = _cluttered(gaps=False)
    frame = s.reset()
    ctl = real_lane_follower(640, 360, F)
    ctl.wheel = 50.0
    assert ctl._window() == ctl.far
    ctl.wheel = 100.0
    assert ctl._window() == ctl.turn_far
    ctl.wheel = 25.0
    assert ctl.turn_far < ctl._window() < ctl.far
    ctl.wheel = 0.0
    ctl.detect(frame)
    assert ctl.window_far == ctl.turn_far
    assert all(math.hypot(*d) <= ctl.turn_far + 1e-6 for d in ctl.dashes)


def test_overlay_never_draws_into_the_sky():
    s = _cluttered(gaps=False)
    frame = s.reset()
    ctl = real_lane_follower(640, 360, F)
    ctl(frame)
    ctl.path = np.array([[20.0, 0.0], [40.0, 0.0], [400.0, 0.0], [2.0, 0.0]])   # far and behind
    out = ctl.annotate(frame.copy(), draw_text=False)
    horizon = int(ctl._ground_to_image([(ctl.far, 0.0)])[0][1])
    yellow = (out[..., 1] > 200) & (out[..., 2] > 200) & (out[..., 0] < 80)
    assert yellow.any() and not yellow[: horizon - 15].any()


def test_simulator_default_has_no_clutter_filters():
    from controller import LaneFollower
    ctl = LaneFollower()
    assert ctl.mat_hsv is None and ctl.turn_far is None and ctl._window() == ctl.far
