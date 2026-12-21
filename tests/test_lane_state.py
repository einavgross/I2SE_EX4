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


# ---- safe recovery (controller/tuning.py RECOVERY), race 2026-12-22 00:24 -------------
from controller.tuning import RECOVERY  # noqa: E402


def test_lost_mid_curve_keeps_the_turn_and_decays_slowly():
    ctl = _ctl()
    for _ in range(15):
        _follow_line(ctl, _arc(0.06))
    turning = ctl._wheel_s
    assert turning > 57
    ctl.kf.x = np.array([-24.0, 85.0])                  # a wild guess (line seen across)
    wheels = []
    for _ in range(int(0.6 * FPS)):
        w, s = ctl(PINK)
        wheels.append(w)
        assert ctl.state == "LOST" and s == ctl.min_speed
    assert min(wheels) > 50                              # never swings the other way
    want = 50 + (turning - 50) * math.exp(-0.6 / RECOVERY["hold_decay_s"])
    assert abs(wheels[-1] - want) < 3                    # back toward straight, slowly


def test_speed_stays_at_v_min_until_the_line_is_seen_on_several_frames():
    ctl = _ctl()
    for _ in range(10):
        _follow_line(ctl, _arc(0.0))
    for _ in range(3):
        ctl(PINK)                                        # lost for a moment
    speeds = []
    for k in range(RECOVERY["reacq_frames"] + 6):
        ctl.state = "LOST" if k == 0 else ctl.state
        ctl._valid_run += 1                              # what __call__ counts
        speeds.append(_follow_line(ctl, _arc(0.0))[1])
    n = RECOVERY["reacq_frames"]
    assert all(s == ctl.min_speed for s in speeds[: n - 1])
    assert speeds[-1] > ctl.min_speed                    # then back up (at speed_rate)
    assert not ctl._recovering


def test_steep_lines_do_not_update_the_filter_but_keep_it_sure():
    ctl = _ctl()
    for _ in range(10):
        _follow_line(ctl, _arc(0.0))
    x = ctl.kf.x.copy()
    z = (-24.0, 85.0, 0.0)                               # a line seen almost across the car
    assert not ctl._kf_usable(z)
    ctl.kf.P = ctl.kf.P * 50
    ctl.kf.seen()
    assert np.allclose(ctl.kf.x, x) and ctl.kf.trace <= np.trace(ctl.kf.r) + 1e-9


def test_outlier_lines_are_rejected():
    ctl = _ctl()
    back = np.array([[28.4, 3.0], [26.2, 10.6], [22.8, 17.9]])   # comes back to the car
    ctl.path_dashes = back
    assert ctl._not_an_outlier(back) is None and ctl.rejected == "backward"
    right, left = _arc(0.0, e_y=10.0), _arc(0.0, e_y=-10.0)
    ctl.path_dashes = None
    ctl.since_dashes = 0.05
    assert ctl._not_an_outlier(right) is not None       # +24 deg
    for _ in range(2):                                   # flips to -24 deg: rejected twice
        assert ctl._not_an_outlier(left) is None and ctl.rejected == "flipped"
    assert ctl._not_an_outlier(left) is not None        # ...then believed: it may be real
    near = np.array([[6.0, 0.0], [7.0, 0.5]])            # target nearer than the view
    assert ctl._not_an_outlier(near) is None and ctl.rejected == "out_of_view"


def test_lost_while_the_turn_tightens_holds_the_hardest_turn():
    """Races 2026-12-22 00:51 / 01:03: a sharp corner at the mat edge, the line leaves the
    view while the wheel is still turning further in."""
    ctl = _ctl()
    for _ in range(8):
        _follow_line(ctl, _arc(0.0))
    for k in (0.02, 0.04, 0.06, 0.08):                   # the turn tightens
        _follow_line(ctl, _arc(k, e_y=2.0 + 30 * k))
    peak = max(w for _, w in ctl._recent)
    assert peak > ctl._wheel_s + 5                       # the smoothed wheel lags behind
    wheels = [ctl(PINK)[0] for _ in range(int(RECOVERY["hold_keep_s"] * FPS))]
    assert ctl._hold_wheel == pytest.approx(peak)
    assert abs(wheels[-1] - peak) < 1.0                  # kept, not eased off yet


def test_the_view_is_wider_on_the_side_the_car_is_turning_to():
    ctl = _ctl()
    ctl.since_dashes = 0.0                               # tracking: the narrow view applies
    right = np.array([30.0, -30.0])
    ctl._wheel_s = 50.0
    assert not ctl._within_side(right, ctl.dash_max_right, ctl.turn_wide_dash).any()
    ctl._wheel_s = 85.0                                  # turning hard right
    assert ctl._within_side(right, ctl.dash_max_right, ctl.turn_wide_dash).tolist() == [True, False]
    ctl._wheel_s = 15.0                                  # hard left
    assert ctl._within_side(right, ctl.dash_max_right, ctl.turn_wide_dash).tolist() == [False, True]
