"""Sharp corners on a second track (race 2026-12-23 19:48): only 2-3 dashes of the line are
seen, ending before the look-ahead, while the line runs off to the side."""
import math

import numpy as np

from controller.tuning import CONTROL
from run_car import real_lane_follower

FPS = 20


def _ctl():
    ctl = real_lane_follower(640, 360, FPS)
    ctl.dt = 1 / FPS
    ctl.max_speed, ctl.min_speed = 20, 16
    ctl.log_events = False
    return ctl


def test_setting_is_live():
    assert CONTROL["extend_short_line"] is True
    assert _ctl().extend_short_line


def test_short_line_is_continued_to_the_look_ahead():
    ctl = _ctl()
    short = np.array([[15.0, -6.0], [18.0, 1.0]])       # the 2 dashes of the race, at 9.03 s
    ext = ctl._extended(short)
    assert len(ext) == 3 and abs(math.hypot(*ext[-1]) - ctl.lookahead) < 1e-6
    d = ext[-1] - short[-1]                              # straight on, along the last stretch
    u = short[1] - short[0]
    assert abs(d[0] * u[1] - d[1] * u[0]) < 1e-6 and d @ u > 0
    fwd, right = ctl._lookahead_point(ext)
    assert math.degrees(math.atan2(right, fwd)) > 15    # the aim stays out to the right
    fwd, right = ctl._lookahead_point(short)
    assert math.degrees(math.atan2(right, fwd)) < 5     # before: almost straight ahead


def test_long_or_backward_lines_are_unchanged():
    ctl = _ctl()
    long = np.column_stack([np.arange(10.0, 40.0, 3.0), np.zeros(10)])
    assert ctl._extended(long) is long                   # reaches the look-ahead already
    back = np.array([[18.0, 0.0], [15.0, 6.0]])          # runs back toward the car
    assert ctl._extended(back) is back
    one = np.array([[18.0, 0.0]])
    assert ctl._extended(one) is one


def test_short_line_keeps_the_wheel_turned():
    """The same short line, followed for a few frames: the wheel stays turned right
    instead of straightening (77 -> 52 % in the race)."""
    wheels = {}
    for extend in (False, True):
        ctl = _ctl()
        ctl.extend_short_line = extend
        ctl.wheel = 77.0
        for _ in range(6):
            ctl.path = ctl.path_dashes = np.array([[15.0, -6.0], [18.0, 1.0]])
            ctl.state = "FOLLOW"
            ctl._follow()
        wheels[extend] = ctl.wheel
    assert wheels[True] > 70 and wheels[True] > wheels[False] + 10
