"""Walls: the solid limit lines are caught scanning from the bottom of the view up, and the
car never drives across them. Run: python -m pytest -q tests/test_walls.py
"""
import json
import math

import numpy as np
import pytest

from car import protocol as P
from run_car import real_lane_follower
from sim import CarParams, RCSim, Track
from sim.camera import CameraParams
from sim.track import TRACKS_DIR

F = P.VIDEO_FPS


def _sim(dashes=True):
    """Like the real car and track (see test_car._realistic_sim); dashes=False: limits only."""
    cfg = json.load(open(TRACKS_DIR / "default.json"))
    track = Track({**cfg, "lane_width_cm": 18, "mat_color": [180, 120, 230], "guide_dash_cm": [3, 3],
                   "center_line_on_mat": dashes})
    camera = CameraParams(width=640, height=360, hfov_deg=120, height_cm=6, pitch_deg=-1.5,
                          forward_cm=6, blur=3, noise_std=3)
    return RCSim(track, car=CarParams(max_speed_cms=200, latency_s=0.25), camera=camera, fps=F)


def _start(s, shift_cm=0.0, yaw_deg=0.0):
    t = s.track
    x, y = t.center[0] + shift_cm * t.right[0]
    return s.reset((x, y, math.atan2(t.tangent[0][1], t.tangent[0][0]) + math.radians(yaw_deg)))


def test_walls_left_and_right_at_the_start():
    s = _sim()
    frame = _start(s)
    ctl = real_lane_follower(640, 360, F)
    ctl(frame)
    left, right = ctl.walls["left"], ctl.walls["right"]
    assert left is not None and right is not None
    assert -12 < left[0, 1] < -6 and 6 < right[0, 1] < 12      # 18 cm lane (the track curves further on)
    assert left[0, 0] < left[-1, 0] and right[0, 0] < right[-1, 0]              # near -> far


def test_line_across_the_front_is_on_its_real_side():
    """Aimed at the left limit: the line crosses in front of the car, mostly on the right
    of the image's center column, and it is still the LEFT wall (the car is right of it)."""
    s = _sim()
    frame = _start(s, -5, -30)
    ctl = real_lane_follower(640, 360, F)
    ctl(frame)
    left = ctl.walls["left"]
    assert left is not None and left[0, 1] > -3                 # caught just ahead of the car
    right = ctl.walls["right"]
    assert right is None or np.median(right[:, 1]) > np.median(left[:, 1]) + 5


def test_guard_turns_away_from_a_wall_ahead():
    s = _sim()
    frame = _start(s, -5, -30)
    ctl = real_lane_follower(640, 360, F)
    ctl(frame)
    assert ctl.wall_free(25) < ctl.guard_cm                     # turning left: across the wall
    ctl.wheel = 25.0
    wheel, speed = ctl._guard(25.0, 20.0)
    assert ctl.guarded and 25 < wheel <= 25 + 40 and speed > 0          # away, never a full swing
    if ctl.wall_free(wheel) < ctl.guard_cm:                              # no clear arc in reach:
        assert ctl.wall_free(wheel) > ctl.wall_free(25) and speed <= ctl.search_speed  # most room, slower


@pytest.mark.parametrize("shift_cm, yaw_deg", [(0, 0), (4, 20), (-4, -20)])
def test_without_dashes_it_follows_the_walls_and_never_crosses(shift_cm, yaw_deg):
    s = _sim(dashes=False)
    frame = _start(s, shift_cm, yaw_deg)
    ctl = real_lane_follower(640, 360, F)
    ctl.max_speed, ctl.min_speed = 25, 20
    states = set()
    for _ in range(20 * F):
        wheel, speed = ctl(frame)
        states.add(ctl.state)
        frame, info = s.step(wheel, speed)
        assert speed > 0
    assert info["off_track_events"] == 0 and info["laps"] + info["progress"] > 1.5
    assert "FOLLOW WALL" in states


def test_guard_leaves_normal_following_alone():
    s = _sim()
    frame = _start(s)
    ctl = real_lane_follower(640, 360, F)
    ctl.max_speed, ctl.min_speed = 25, 20
    guarded = 0
    for _ in range(20 * F):
        wheel, speed = ctl(frame)
        guarded += ctl.guarded
        frame, info = s.step(wheel, speed)
    assert info["off_track_events"] == 0 and info["laps"] >= 1
    assert guarded < 0.03 * 20 * F


def test_simulator_default_has_no_walls_or_guard():
    from controller import LaneFollower
    ctl = LaneFollower()
    assert not ctl.walls_on and not ctl.guard_cm and not ctl.arcs
