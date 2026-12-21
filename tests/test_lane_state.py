"""Step 3: covariance-gated state hold and safe LOST recovery (controller/tuning.py STATE)."""
import math

import numpy as np
import pytest

from car import protocol as P
from controller.lane_follower import LaneFollower
from controller.lane_state import STATION_CM, LaneKalman, measure_line
from controller.tuning import STATE
from run_car import real_lane_follower

FPS = 20
PINK = np.zeros((360, 640, 3), np.uint8)
PINK[:] = (180, 105, 255)                               # BGR: the mat, no line on it
GREY = np.full((360, 640, 3), 128, np.uint8)            # the floor


def _ctl():
    ctl = real_lane_follower(640, 360, FPS)
    ctl.dt = 1 / FPS
    ctl.max_speed, ctl.min_speed = 20, 16
    ctl.log_events = False
    return ctl


def _arc(curv, n=12, step=3.0, e_y=0.0, start=10.0):
    """Points along a line starting at (start, e_y) with this curvature (+ = right)."""
    s = np.arange(n) * step
    h = curv * s
    fwd = start + np.concatenate([[0], np.cumsum(np.cos(h[:-1]) * step)])
    right = e_y + np.concatenate([[0], np.cumsum(np.sin(h[:-1]) * step)])
    return np.column_stack([fwd, right])


def _follow_line(ctl, path):
    """One frame on which the follower saw this line."""
    ctl.path = ctl.path_dashes = path
    v, yaw = ctl._car_motion()
    ctl.kf.predict(v, yaw, ctl.dt, lost=False)
    ctl.kf.update(measure_line(path))
    ctl._set_reason(None)
    ctl.state = "FOLLOW"
    ctl.last_cmd = ctl._follow()
    return ctl.last_cmd


def test_measure_line():
    e_y, e_psi, k = measure_line(np.column_stack([np.arange(10.0, 40.0, 3), np.full(10, 4.0)]))
    assert e_y == pytest.approx(4.0) and e_psi == pytest.approx(0.0) and k == pytest.approx(0.0)
    f = np.arange(10.0, 40.0, 3)
    e_y, e_psi, _ = measure_line(np.column_stack([f, -2 + f * math.tan(math.radians(10))]))
    at = STATION_CM * math.tan(math.radians(10))         # where it crosses the station
    assert e_y == pytest.approx(-2.0 + at, abs=1e-6) and e_psi == pytest.approx(10.0)
    assert measure_line(_arc(0.04))[2] == pytest.approx(0.04, rel=0.05)
    assert measure_line(_arc(-0.04))[2] == pytest.approx(-0.04, rel=0.05)
    assert measure_line(None) is None and measure_line(np.zeros((1, 2))) is None


def test_kalman_predicts_from_the_car_motion():
    kf = LaneKalman()
    kf.update((0.0, 0.0, 0.0))
    kf.predict(v_cms=30, yaw_rate_deg=20, dt=0.5, lost=True)    # the car turns right
    assert kf.x[1] == pytest.approx(-10.0)              # so the line now heads left of it
    p0 = kf.trace
    kf.predict(30, 0, 0.5, lost=True)
    assert kf.x[0] < 0 and kf.trace > p0                # it drifts left; less sure
    kf.update((0.0, 0.0))
    assert kf.trace < p0                                # a measurement makes it sure again


def test_settings_are_live_only():
    ctl = _ctl()
    assert ctl.p_max == STATE["p_max"] and ctl.tau_track == STATE["tau_track"]
    assert LaneFollower().p_max is None                 # the simulator default: off


def test_lost_in_a_turn_keeps_turning_then_stops_with_a_reason():
    ctl = _ctl()
    for _ in range(15):
        _follow_line(ctl, _arc(0.06))
    turning = ctl.wheel
    assert turning > 57
    log = []
    for k in range(int(1.6 * FPS)):
        w, s = ctl(PINK)                                 # on the mat, no line in view
        log.append((w, s, ctl.state, ctl.reason))
    moving = [x for x in log if x[1] > 0]
    assert moving and all(x[2] == "LOST" and x[3] == "no_center" for x in moving)
    assert all(x[0] > 55 for x in moving)               # keeps turning the way it was
    t_stop = len(moving) / FPS
    assert 0.6 <= t_stop <= 1.3                          # p_max, a bit under a second
    assert log[-1][1] == 0 and log[-1][2] == "LOST - STOPPED" and log[-1][3] == "high_uncertainty"
    assert ctl.kf.trace > ctl.p_max


def test_off_the_mat_stops_at_once():
    ctl = _ctl()
    for _ in range(10):
        _follow_line(ctl, _arc(0.0))
    w, s = ctl(GREY)
    assert s == 0 and ctl.state == "LOST - STOPPED" and ctl.reason == "off_track"


def test_reacquire_is_blended():
    ctl = _ctl()
    for _ in range(10):
        _follow_line(ctl, _arc(0.0))
    for _ in range(5):
        ctl(PINK)
    assert ctl.state == "LOST"
    held = ctl.wheel
    ctl.state = "LOST"                                   # the line comes back, far right
    ctl.resume()
    ctl._blend = [held, 0.0]
    wheels = []
    for _ in range(int(STATE["blend_s"] * FPS) + 3):
        wheels.append(_follow_line(ctl, _arc(0.0, e_y=8.0))[0])
    steps = np.abs(np.diff([held] + wheels))
    assert wheels[-1] > held + 10                        # it does go to the new line...
    assert steps.max() < 0.75 * (ctl.wheel_rate / FPS)  # ...more gently than the slew limit
    assert ctl._blend is None and ctl.reason is None


def test_low_confidence_reason():
    ctl = _ctl()
    for _ in range(10):
        _follow_line(ctl, _arc(0.0))
    ctl.path_dashes = np.zeros((2, 2))                   # a line was found but rejected
    ctl.detect = lambda frame: False
    ctl(PINK)
    assert ctl.state == "LOST" and ctl.reason == "low_conf"
    ctl.path_dashes = None                               # nothing like a line at all
    ctl(PINK)
    assert ctl.reason == "no_center"
