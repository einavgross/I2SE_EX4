"""Tracks drawn with long, widely spaced dashes (races 2026-12-27: straight off at the corners)."""
import json
import math

import numpy as np
import pytest

from controller.tuning import PERCEPTION
from run_car import CURVE_SPEED, real_lane_follower
from tests.test_sharp_corners import _ctl, _mat_with, _piece

# Race 2026-12-27 17:01:22 at 4.61 s: the corner, and the long dash after it.
CORNER = np.array([[19.0, -3.0], [25.0, 7.0], [28.0, 20.0]])


def _chain(lengths, dashes=CORNER, areas=3.0, **settings):
    ctl = _ctl()
    for k, v in settings.items():
        setattr(ctl, k, v)
    ctl.since_dashes = 0.0
    ctl.path = np.array([[19.0, -3.0], [25.0, -3.0]])    # until now it ran straight ahead
    ctl.dash_lengths = np.array(lengths, float)
    ctl.dash_areas = np.broadcast_to(np.asarray(areas, float), len(dashes)).copy()
    return ctl.chain(np.asarray(dashes, float)).tolist()


def test_settings_are_live():
    assert PERCEPTION["long_dash_cm"] == 13.0
    assert _ctl().long_dash == 13.0


def test_the_line_goes_on_over_a_long_dash_in_a_corner():
    assert _chain([6.0, 11.0, 6.0], long_dash=None) == CORNER[:1].tolist()   # before: it ended
    assert _chain([6.0, 11.0, 6.0]) == CORNER.tolist()


def test_a_usual_dash_comes_before_a_long_one():
    """Border pieces can be as long: a long dash never takes the place of a usual one."""
    dashes = [[18.0, -3.0], [22.0, 2.0], [24.0, -3.0], [30.0, -3.0]]
    assert _chain([3.5, 10.0, 3.5, 3.5], dashes) == [dashes[0], dashes[2], dashes[3]]


def test_the_line_does_not_start_with_an_unknown_long_dash():
    dashes = [[20.0, 0.0], [18.0, -9.0], [24.0, -9.0]]
    assert _chain([11.0, 3.5, 3.5], dashes)[0] == [18.0, -9.0]


def test_short_dashes_are_not_linked_over_the_wide_gap():
    dashes = [[18.0, -3.0], [24.0, -3.0], [30.0, 8.0]]
    assert _chain([3.5, 3.5, 3.5], dashes) == dashes[:2]


def test_a_long_dash_is_found_but_a_border_line_is_not():
    ctl = _ctl()
    img = _mat_with(ctl, [_piece((13.0, -9.0), (34.0, -9.0), 15)],
                    [_piece((14.0, 0.0), (18.0, 0.0)), _piece((21.0, 0.0), (31.0, 0.0), 12)])
    found = ctl.find_dashes(img)
    assert len(ctl.dash_lengths) == len(ctl.dash_areas) == len(found)
    assert ((np.abs(found[:, 1]) < 2) & (ctl.dash_lengths > 8)).sum() == 1
    assert not (found[:, 1] < -6).any()
    ctl.long_dash = None
    found = ctl.find_dashes(img)
    assert not (ctl.dash_lengths[np.abs(found[:, 1]) < 2] > 8).any()


def _laps(dash_gap, seconds=22, **settings):
    """The sharp-corner benchmark track with these dashes, a car that reacts like the real one."""
    from benchmark_sim import corners_centerline
    from sim import CarParams, RCSim, Track
    from sim.camera import CameraParams
    from sim.track import TRACKS_DIR
    cfg = json.load(open(TRACKS_DIR / "default.json"))
    cfg.update(centerline=corners_centerline(14.0), lane_width_cm=18, mat_color=[180, 120, 230],
               guide_dash_cm=list(dash_gap))
    s = RCSim(Track(cfg), fps=19, camera=CameraParams(
        width=640, height=360, hfov_deg=120, height_cm=6, pitch_deg=-1.5, forward_cm=6, blur=3, noise_std=3),
        car=CarParams(max_speed_cms=330, wheelbase_cm=4.5, steer_trim_deg=4.8, latency_s=0.16))
    frame = s.reset()
    s.camera.p.pitch_deg = -0.5
    ctl = real_lane_follower(640, 360, 19)
    ctl.log_events = False
    ctl.max_speed, ctl.min_speed = 20, 20 * CURVE_SPEED
    for k, v in settings.items():
        setattr(ctl, k, v)
    worst, stopped, info = 0.0, 0, None
    for _ in range(int(seconds * 19)):
        wheel, speed = ctl(frame)
        frame, info = s.step(wheel, speed)
        worst = max(worst, abs(info["lateral_offset_cm"]))
        stopped = stopped + 1 if speed == 0 else 0
        if stopped > 20:
            break
    return info["laps"], stopped > 20, worst


def test_drives_a_sharp_track_with_long_dashes():
    laps, stopped, _ = _laps((7, 3.5), long_dash=None)
    assert laps == 0 and stopped                         # before: off at a corner
    laps, stopped, worst = _laps((7, 3.5))
    assert laps >= 1 and not stopped and worst < 13      # the middle of the car, cm


# ------------------------------------------- the bend, or the border line straight ahead
# Race 2026-12-27 18:20:47 at 4.71 s: the dashes of the bend, and border pieces at (33, -2), (33, -8).
BEND = [[23.0, -2.0], [26.0, 3.0], [27.0, 7.0], [30.0, 17.0]]
BORDER = [[33.0, -2.0], [33.0, -8.0]]


def test_a_close_dash_of_the_bend_comes_before_the_border_straight_ahead():
    dashes, lengths = BEND + BORDER, [4.0, 4.0, 4.0, 7.0, 7.5, 1.5]
    assert _chain(lengths, dashes, near_turn=None) == [BEND[0], BORDER[0]]   # before: straight off
    assert _chain(lengths, dashes) == BEND


def test_a_long_link_never_skips_closer_dashes():
    """Same race at 4.56 s: a long border piece 13 cm away was linked over small dashes."""
    dashes = [[14.0, -1.0], [26.0, -1.0], [30.0, 4.0], [31.0, 10.0], [34.0, -11.0]]
    lengths = [6.0, 6.0, 2.0, 3.0, 7.0]
    areas = [1.0, 3.0, 0.8, 1.4, 4.6]                    # small ones, worn by the glare
    assert _chain(lengths, dashes, areas, near_turn=None)[-1] == dashes[-1]
    now = _chain(lengths, dashes, areas)
    assert now[2] == dashes[2] and dashes[-1] not in now


def test_on_a_straight_the_next_dash_still_comes_first():
    dashes = [[18.0, -3.0], [24.0, -3.0], [30.0, -3.0], [22.0, 2.0], [27.0, 3.0]]
    assert _chain([4.0] * 5, dashes) == dashes[:3]
