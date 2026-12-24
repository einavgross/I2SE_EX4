"""Smoother steering on the real car: target jump limit, untrusted limits, low-passed
derivative, speed rate and holding the turn when the line is lost for a moment."""
import math

import numpy as np

from car import protocol as P
from controller.lane_follower import LaneFollower
from run_car import real_lane_follower

FPS = 20


def _ctl(pursuit=False):
    ctl = real_lane_follower(640, 360, FPS)
    ctl.dt = 1 / FPS
    if not pursuit:             # the 8 deg/frame target-angle clamp (step 2 off); the
        ctl.kappa_tau = None    # curvature version is tested in test_curvature_control.py
    ctl.max_speed, ctl.min_speed = 20, 16
    return ctl


def _line(angle_deg):
    """Dash centers from the car toward `angle_deg` (+ = right)."""
    r = np.arange(12.0, 46.0, 5.5)
    a = math.radians(angle_deg)
    return np.column_stack([r * math.cos(a), r * math.sin(a)])


def _drive(ctl, path, state="FOLLOW"):
    ctl.path = path
    return ctl._follow(state)


def test_a_misread_target_moves_the_angle_at_most_8_deg_per_frame():
    ctl = _ctl()
    for _ in range(10):
        _drive(ctl, _line(0))
    _drive(ctl, _line(40))                              # one bad frame: 40 deg off
    assert abs(ctl.angle_f) <= 8.0 + 1e-9
    for _ in range(10):                                 # back on the line: back to 0
        _drive(ctl, _line(0))
    assert abs(ctl.angle_f) < 0.5


def test_a_real_curve_is_followed_within_a_few_frames():
    ctl = _ctl()
    for _ in range(10):
        _drive(ctl, _line(0))
    for _ in range(4):                                  # the line really turns 30 deg
        _drive(ctl, _line(30))
    assert abs(ctl.angle_f - 30) < 1e-6
    assert ctl.wheel > 70


def test_limits_far_from_the_steering_are_not_trusted():
    ctl = _ctl()
    for _ in range(5):
        _drive(ctl, _line(0))
    half = ctl.lane_width / 2
    f = np.arange(10.0, 45.0, 2.0)
    ctl.limits = {"left": np.column_stack([f, np.full_like(f, -half)]), "right": None}
    assert ctl._trusted_limits() is not None            # straight ahead: fine
    far = np.column_stack([f, 25 + np.full_like(f, -half)])   # its center ~40 deg right
    ctl.limits = {"left": far, "right": None}
    assert ctl._trusted_limits() is None


def test_derivative_is_low_passed():
    def kick(d_tau):
        ctl = _ctl()
        ctl.d_tau, ctl.wheel_rate, ctl.delta_u_max = d_tau, math.inf, None   # only D differs
        for _ in range(10):
            _drive(ctl, _line(0))
        before = ctl.wheel
        _drive(ctl, _line(8))
        return abs(ctl.wheel - before)
    assert kick(0.1) < 0.75 * kick(0.0)   # P 8.8 %, D 9.6 % -> 3.7 %


def test_speed_changes_at_most_20_per_second():
    ctl = _ctl()
    speeds = [_drive(ctl, _line(0))[1] for _ in range(10)]
    speeds += [_drive(ctl, _line(30))[1] for _ in range(10)]
    assert np.abs(np.diff(speeds)).max() <= 20 / FPS + 1e-9
    assert min(speeds) >= 16


def test_line_lost_in_a_turn_keeps_turning_then_stops():
    ctl = _ctl()
    ctl.p_max = None                                    # the hold before step 3 (Kalman)
    blank = np.full((360, 640, 3), 128, np.uint8)
    for _ in range(10):
        wheel, speed = _drive(ctl, _line(25))
    turning = wheel
    for k in range(int(1.2 * FPS)):
        w, s = ctl(blank)
        if (k + 1) / FPS <= 0.75:
            assert s > 0 and w == turning               # still turning, no jerk
    assert s == 0 and ctl.state == "LOST - STOPPED"


def test_simulator_defaults_are_unchanged():
    ctl = LaneFollower(fps=P.VIDEO_FPS)
    assert math.isinf(ctl.target_jump) and math.isinf(ctl.limits_max_dev)
    assert ctl.d_tau == 0 and math.isinf(ctl.speed_rate) and ctl.hold_s == 0.3
