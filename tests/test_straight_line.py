"""No zigzag on straights (race 2026-12-24 22:36), and corners steered exactly as before."""
import math

import numpy as np
import pytest

from controller.tuning import CONTROL
from run_car import CURVE_SPEED, real_lane_follower

FPS = 19
STRAIGHT = np.column_stack([np.arange(15.0, 46.0), np.zeros(31)])


def _ctl(wheel=42.5, **settings):
    """A follower that has been sending this wheel for a while."""
    ctl = real_lane_follower(640, 360, FPS)
    ctl.log_events = False
    ctl.dt = 1 / FPS
    ctl.max_speed, ctl.min_speed = 20, 16
    for k, v in settings.items():
        setattr(ctl, k, v)
    ctl.straightness = 1.0
    ctl._sent.extend([(ctl.dt, wheel, 18.0)] * 10)
    return ctl


def _aim(ctl, line):
    fwd, right = ctl._calm_on_straights(line, *ctl._lookahead_point(line), "FOLLOW")
    return math.degrees(math.atan2(right, fwd))


def _sim(max_speed_cms, trim_deg, latency_s):
    """The simulator with the real car's response on that race's straights."""
    from benchmark_sim import make_sim
    from sim import CarParams, RCSim
    s = make_sim("default")
    car = CarParams(max_speed_cms=max_speed_cms, wheelbase_cm=4.5, steer_trim_deg=trim_deg, latency_s=latency_s)
    return RCSim(s.track, car=car, camera=s.camera.p, fps=FPS)


def _swing(sim, seconds=9, **settings):
    """Drive; how much the wheel swings on the straight parts (std, %), and off-track events."""
    ctl = real_lane_follower(640, 360, FPS)
    ctl.log_events = False
    ctl.max_speed, ctl.min_speed = 20, 20 * CURVE_SPEED
    for k, v in settings.items():
        setattr(ctl, k, v)
    t = sim.track
    x, y = t.center[0] + 4 * t.right[0]                 # 4 cm off and 15 deg askew
    frame = sim.reset((x, y, math.atan2(t.tangent[0][1], t.tangent[0][0]) + math.radians(15)))
    step = t.length / len(t.center)
    wheels, info = [], None
    for i in range(int(seconds * FPS)):
        wheel, speed = ctl(frame)
        frame, info = sim.step(wheel, speed)
        idx = t.locate(sim.car.x, sim.car.y)[0]
        ahead = t.tangent[(idx + np.arange(0, 35, 3) / step).astype(int) % len(t.center)]
        if i > FPS and (ahead @ ahead[0]).min() > math.cos(math.radians(6)):
            wheels.append(wheel)
    return float(np.std(wheels)), info["off_track_events"]


def test_settings_are_live():
    assert real_lane_follower(640, 360, 25).straight_delay == CONTROL["straight_delay_s"] == 0.21


def test_a_turn_already_sent_is_not_steered_twice():
    line = STRAIGHT + [0.0, 3.0]                         # the line is 3 cm to the right
    plain = math.degrees(math.atan2(*ctl_point(line)))
    assert _aim(_ctl(42.5), line) == pytest.approx(plain, abs=3.0)   # nothing under way: same
    assert _aim(_ctl(62.0), line) < plain - 8            # already turning right: less
    assert _aim(_ctl(23.0), line) > plain + 8            # turning away: more


def ctl_point(line):
    fwd, right = real_lane_follower(640, 360, FPS)._lookahead_point(line)
    return right, fwd


@pytest.mark.parametrize("case", ["bend", "short", "hard turn", "limits"])
def test_corners_are_steered_as_before(case):
    ctl, line, state = _ctl(60.0), STRAIGHT, "FOLLOW"
    if case == "bend":                                   # a corner comes into view
        s = np.arange(0, 31.0)
        line = np.column_stack([15 + s - 0.004 * s ** 2, 0.012 * s ** 2])
    elif case == "short":
        line = STRAIGHT[:12]
    elif case == "hard turn":                            # in a corner, or just out of it
        ctl._sent[-3] = (ctl.dt, 85.0, 16.0)
    else:
        state = "FOLLOW LIMITS"
    before = ctl._lookahead_point(line)
    assert ctl._calm_on_straights(line, *before, state) == before
    assert ctl.straightness == 0.0


def test_zigzag_is_gone_with_the_real_cars_response():
    old, _ = _swing(_sim(400, 4.8, 0.18), straight_delay=None)
    new, off = _swing(_sim(400, 4.8, 0.18))
    assert old > 3.5 and new < 0.4 * old and off == 0


@pytest.mark.parametrize("speed, trim", [(200, 4.8), (400, 0.0)])
def test_weak_battery_or_other_trim_does_not_start_a_zigzag(speed, trim):
    swing, off = _swing(_sim(speed, trim, 0.18))
    assert swing < 4 and off == 0
