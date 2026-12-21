"""Step 2: curvature-aware speed and steering slew-rate clamp (controller/tuning.py CONTROL)."""
import math

import numpy as np
import pytest

from car import protocol as P
from controller.lane_follower import LaneFollower
from controller.tuning import CONTROL
from run_car import real_lane_follower


def _ctl(**over):
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.dt = 1 / P.VIDEO_FPS
    ctl.max_speed, ctl.min_speed = 20.0, 16.0
    for k, v in over.items():
        setattr(ctl, k, v)
    return ctl


def _line_to(right, fwd=40.0, n=9):
    """A straight dash chain from just ahead of the car to (fwd, right)."""
    t = np.linspace(0.25, 1.0, n)
    return np.column_stack([t * fwd, t * right])


def test_live_settings_use_step_2():
    ctl = _ctl()
    assert ctl.kappa_tau == CONTROL["kappa_tau_s"] and ctl.k_kappa == CONTROL["k_kappa"]
    assert ctl.delta_u_max == CONTROL["delta_u_max"]
    plain = LaneFollower()                                  # the simulator default: all off
    assert plain.kappa_tau is None and plain.k_kappa is None and plain.delta_u_max is None


def test_pure_pursuit_curvature():
    ctl = _ctl(kappa_tau=0.0)
    ctl._pursuit_angle(24.0, 0.0, "FOLLOW")
    assert ctl.kappa == pytest.approx(0.0)
    ctl._pursuit_angle(24.0, 5.0, "FOLLOW")
    L = math.hypot(24.0, 5.0)
    assert ctl.kappa == pytest.approx(2 * math.sin(math.atan2(5.0, 24.0)) / L)
    # Returned as the angle of that arc at the look-ahead distance: same sign, near alpha.
    want = math.degrees(math.asin(math.sin(math.atan2(5.0, 24.0)) * ctl.lookahead / L))
    assert ctl.angle_f == pytest.approx(want)
    ctl._pursuit_angle(24.0, -5.0, "FOLLOW")
    assert ctl.kappa < 0                                    # left is negative


def test_pursuit_length_is_bounded():
    ctl = _ctl(kappa_tau=0.0)
    ctl._pursuit_angle(5.0, 2.0, "FOLLOW")                  # near point: does not over-steer
    assert ctl.kappa == pytest.approx(2 * math.sin(math.atan2(2.0, 5.0)) / CONTROL["pursuit_min_l_cm"])
    ctl._pursuit_angle(45.0, 15.0, "FOLLOW")                # far point: does not under-steer
    assert ctl.kappa == pytest.approx(2 * math.sin(math.atan2(15.0, 45.0)) / CONTROL["pursuit_max_l_cm"])


def test_kappa_is_low_passed_and_jumps_are_cut():
    ctl = _ctl()
    ctl._pursuit_angle(28.0, 0.0, "FOLLOW")
    ctl._pursuit_angle(28.0, 20.0, "FOLLOW")                # sudden hard right
    assert 0 < ctl.kappa_f <= CONTROL["kappa_jump_per_cm"] + 1e-9
    assert ctl.kappa_f < ctl.kappa
    ctl.kappa_f = 0.0
    ctl._pursuit_angle(28.0, 20.0, "FOLLOW LIMITS")         # the solid lines: trusted less
    assert ctl.kappa_f <= CONTROL["limits_kappa_jump_per_cm"] + 1e-9
    for _ in range(40):                                     # a lasting turn is reached
        ctl._pursuit_angle(28.0, 20.0, "FOLLOW")
    assert ctl.kappa_f == pytest.approx(ctl.kappa, rel=1e-3)


def test_wheel_slew_rate_is_clamped():
    ctl = _ctl()
    ctl.dt = 0.2                                            # a slow frame: wheel_rate allows 60
    ctl.path = _line_to(-5.0)
    ctl._follow()
    before = ctl.wheel
    ctl.path = _line_to(30.0)                               # target swings hard right
    ctl._follow()
    assert 0 < ctl.wheel - before <= CONTROL["delta_u_max"] + 1e-9


@pytest.mark.parametrize("right", [0.0, 4.0, -8.0, 20.0])
def test_speed_follows_curvature(right):
    ctl = _ctl(kappa_tau=0.0)
    ctl.speed = 0.0                                         # standing: no speed ramp
    ctl.path = _line_to(right)
    ctl._follow()
    want = np.clip(ctl.max_speed / (1 + CONTROL["k_kappa"] * abs(ctl.kappa_f)),
                   ctl.min_speed, ctl.max_speed)
    assert ctl.speed == pytest.approx(want)
    if right == 0.0:
        assert ctl.speed == pytest.approx(ctl.max_speed)    # straight: full speed
    if right == 20.0:
        assert ctl.speed == pytest.approx(ctl.min_speed)    # sharp: curve speed
