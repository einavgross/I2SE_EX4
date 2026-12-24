"""Race 2026-12-21 20:36: in a left turn the car followed two pieces of the outer limit
(seen across the car) and drove off the mat, then followed lines on the floor. The dashed
line is now looked for only where it can be."""
import numpy as np

from car import protocol as P
from controller.lane_follower import LaneFollower
from run_car import real_lane_follower
from tests.test_car import _realistic_sim


def _ctl():
    return real_lane_follower(640, 360, P.VIDEO_FPS)


def _with(ctl, dashes, areas):
    ctl.find_dashes = lambda frame: (setattr(ctl, "dash_areas", np.asarray(areas, float)),
                                     np.asarray(dashes, float))[1]
    return ctl.detect(None)


def test_first_dash_near_the_cars_axis_and_none_far_to_the_side():
    ctl = _ctl()
    assert _with(ctl, [[20, 22], [26, 24], [32, 26]], [4, 4, 4])       # start: whole view
    ctl.path, ctl.since_dashes = None, 0.0              # following: near the axis only
    assert not _with(ctl, [[20, 22], [26, 24], [32, 26]], [4, 4, 4])   # starts 22 cm aside
    assert _with(ctl, [[20, 15], [26, 17], [32, 19]], [4, 4, 4])       # 15 cm: still ahead
    ctl.path = None
    assert _with(ctl, [[15, 0], [21, 2], [27, 30]], [4, 4, 4])
    assert len(ctl.path_dashes) == 2                    # the dash 30 cm aside is dropped


def test_two_small_dashes_across_the_car_are_a_broken_solid_line():
    ctl = _ctl()
    assert not _with(ctl, [[23, -2], [24, 2]], [1.0, 1.0])     # race 20:36, frame 306
    ctl.path = None
    assert _with(ctl, [[23, -2], [24, 2]], [4.0, 1.0])         # a real dash among them
    ctl.path = None
    assert _with(ctl, [[20, -5], [26, -9]], [1.0, 1.0])        # 34 deg: along the car
    ctl.path = None
    assert _with(ctl, [[20, 0], [21, 5], [22, 10]], [1, 1, 1]) # 3 dashes: a real line


def test_dashes_only_on_the_pink_mat():
    s = _realistic_sim()
    frame = s.reset()
    ctl = _ctl()
    assert len(ctl._where_the_line_can_be(ctl.find_dashes(frame), frame)) >= 3
    hsv_pink = ctl._mat_mask(frame)
    assert hsv_pink[ctl.visible].mean() > 0.3
    floor = frame.copy()                                # the same lines on a grey floor
    grey = floor.mean(axis=2, keepdims=True).astype(np.uint8)
    floor[:] = np.repeat(grey, 3, axis=2)
    assert len(ctl._where_the_line_can_be(ctl.find_dashes(floor), floor)) == 0
    assert not ctl.detect(floor)


def test_simulator_defaults_have_no_view_limits():
    ctl = LaneFollower(fps=P.VIDEO_FPS)
    assert ctl.start_max_right is None and ctl.dash_max_right is None
    assert ctl.mat_hsv is None and ctl.cross_max is None
