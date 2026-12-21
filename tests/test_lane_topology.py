"""Step 1: lane topology and robust curve fitting (controller/tuning.py PERCEPTION)."""
import math

import numpy as np

from car import protocol as P
from controller.lane_follower import LaneFollower
from run_car import real_lane_follower


def _ctl():
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.dt = 1 / P.VIDEO_FPS
    return ctl


def _arc(radius, n=8, step=5.5, start=(12.0, 0.0)):
    """Dash centers along a left curve of this radius (inf = straight)."""
    s = np.arange(n) * step
    if math.isinf(radius):
        return np.column_stack([start[0] + s, np.full(n, start[1])])
    a = s / radius
    return np.column_stack([start[0] + radius * np.sin(a), start[1] - radius * (1 - np.cos(a))])


def test_robust_fit_ignores_one_bad_dash():
    ctl = _ctl()
    pts = _arc(40.0)
    bad = pts.copy()
    bad[4, 1] += 4.0                                    # one dash 4 cm off the line
    fit, _ = ctl._robust_fit(bad)
    off, _ = ctl._side_distance(pts, fit)
    assert np.abs(off).max() < 1.0                      # the curve stays on the real line
    plain = [np.polyfit(np.arange(8.0), bad[:, k], 2) for k in range(2)]
    assert np.abs(np.polyval(plain[1], 4.0) - pts[4, 1]) > np.abs(off).max()


def test_curvature_bound_and_fold():
    ctl = _ctl()
    assert ctl._sane_line(_arc(30.0)) is not None       # a normal curve
    assert ctl._sane_line(_arc(5.0, n=6, step=3.0)) is None and ctl.rejected in ("too_curved", "folded")
    zigzag = np.array([[12, 0], [16, 3], [20, -3], [24, 3], [28, -3]], float)
    assert ctl._sane_line(zigzag) is None and ctl.rejected == "folded"


def test_a_line_that_jumps_sideways_is_rejected():
    ctl = _ctl()
    assert ctl._sane_line(_arc(np.inf)) is not None
    assert ctl._sane_line(_arc(np.inf, start=(12.0, 12.0))) is None and ctl.rejected == "jumped"
    assert ctl._sane_line(_arc(np.inf, start=(12.0, 2.0))) is not None   # small move: fine
    ctl._fit_age = 1.0                                  # old reference: not checked
    assert ctl._sane_line(_arc(np.inf, start=(12.0, 14.0))) is not None


def test_limits_must_stay_on_their_side_of_the_dashed_line():
    ctl = _ctl()
    f = np.arange(10.0, 45.0, 2.0)
    ctl.path = np.column_stack([f, np.zeros_like(f)])
    ctl.limits = {"left": np.column_stack([f, np.full_like(f, -9.0)]),
                  "right": np.column_stack([f, np.full_like(f, 9.0)])}
    ctl._check_topology()
    assert ctl.limits["left"] is not None and ctl.limits["right"] is not None
    crossing = np.column_stack([f, np.linspace(-9.0, 9.0, len(f))])   # runs across the line
    ctl.limits = {"left": crossing, "right": np.column_stack([f, np.full_like(f, 9.0)])}
    ctl._check_topology()
    assert ctl.limits["left"] is None and ctl.limits["right"] is not None


def test_simulator_defaults_are_off():
    ctl = LaneFollower(fps=P.VIDEO_FPS)
    assert ctl.fit_huber is None and ctl.fold_max is None and ctl.topology_max_wrong is None
    assert ctl._sane_line(_arc(5.0, n=6, step=3.0)) is not None


def test_faint_far_dashes_are_found():
    """Far dashes on a bright, low-contrast part of the mat (race 2026-12-21 22:32)."""
    from tests.test_car import _realistic_sim
    s = _realistic_sim()
    frame = s.reset()
    for _ in range(10):
        frame, _ = s.step(50, 20)
    faded = frame.astype(float)
    top = slice(0, int(frame.shape[0] * 0.62))          # the far part of the view
    faded[top] = 255 - (255 - faded[top]) * 0.45
    faded = faded.clip(0, 255).astype(np.uint8)
    ctl = _ctl()
    ctl.local_dark = None
    seen = ctl.find_dashes(frame)
    old = ctl.find_dashes(faded)
    ctl.local_dark = 0.8
    new = ctl.find_dashes(faded)
    assert old[:, 0].max() < 35 <= new[:, 0].max()    # the far dashes come back
    for d in seen:                                       # ...at the real dashes
        assert np.hypot(*(new - d).T).min() < 1.0


def _corner(turns=(45.0, 25.0), step=7.0):
    """Dashes along a line that goes straight ahead, then turns right ~70 deg over two
    dashes (like the corners of race 2026-12-21 23:13), then straight again."""
    pts, p, h = [], np.array([14.0, 0.0]), 0.0
    for k in range(6):
        pts.append(p.copy())
        if k in (2, 3):
            h += math.radians(turns[k - 2])
        p = p + step * np.array([math.cos(h), math.sin(h)])
    return np.array(pts)


def test_a_sharp_corner_is_chained():
    pts = _corner()
    ctl = _ctl()
    ctl.path = None
    ctl.dash_areas = np.full(len(pts), 3.0)
    assert len(ctl.chain(pts)) == len(pts)              # all the way round the corner
    ctl.link_sharp = None
    assert len(ctl.chain(pts)) == 3                      # the old rule stopped at the bend


def test_sharp_links_only_to_full_dashes_and_only_as_a_last_resort():
    pts = _corner()
    ctl = _ctl()
    ctl.path = None
    ctl.dash_areas = np.full(len(pts), 3.0)
    ctl.dash_areas[3:] = 1.0                             # pieces of a solid line, not dashes
    assert len(ctl.chain(pts)) == 3
    # A dash straight on is taken before a sharper one, even if the sharper one is nearer.
    straight = np.array([[14.0, 0.0], [21.0, 0.0], [28.0, 0.0], [36.5, 0.0], [32.0, 5.0]])
    ctl.dash_areas = np.full(len(straight), 3.0)
    assert ctl.chain(straight)[-1].tolist() == [36.5, 0.0]


def test_a_corner_coming_into_view_is_not_a_jump():
    ctl = _ctl()
    ctl.path = None
    straight = np.column_stack([np.arange(14.0, 42.0, 7.0), np.zeros(4)])
    assert ctl._sane_line(straight) is not None
    corner = _corner()
    assert ctl._sane_line(corner) is not None and ctl.rejected is None
    ctl._sane_line(straight)
    side = straight + [0.0, 12.0]                        # the whole line moved sideways
    assert ctl._sane_line(side) is None and ctl.rejected == "jumped"
