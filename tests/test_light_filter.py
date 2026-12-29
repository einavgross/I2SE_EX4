"""The light filter: even light, true colours, lines and dashes kept, and its switch."""
import cv2
import numpy as np
import pytest

import run_car
from controller.light_filter import GAIN
from controller.tuning import PERCEPTION
from tests.test_sharp_corners import _ctl, _mat_with, _piece

DASHES = [_piece((f, 0.0), (f + 3.2, 0.0)) for f in (14.0, 20.0, 26.0, 32.0)]
BORDERS = [_piece((12.0, s), (40.0, s), 20) for s in (-9.0, 9.0)]


def _picture(ctl):
    """The mat with its lines, coloured and lit like the real one."""
    img = _mat_with(ctl, BORDERS, DASHES)
    img[np.all(img == (180, 105, 255), axis=2)] = (120, 75, 170)
    return img


def _lit(img, kind):
    x = np.linspace(0, 1, img.shape[1])[None, :, None]
    if kind == "uneven":
        m = 0.6 + 0.7 * x
    else:                                                # a soft shadow over half the lane
        m = 1 - 0.45 / (1 + np.exp((x - 0.5) / 0.02))
    return np.clip(img * m, 0, 255).astype(np.uint8)


def _views(kind=None):
    ctl = _ctl()
    img = _picture(ctl)
    view = ctl._warp(img if kind is None else _lit(img, kind), (255, 255, 255))
    return ctl, view, ctl._light.apply(view)


def _mat(ctl, view):
    return ctl._light._mat(view) & ctl.visible & (view.max(axis=2) > 60)


def test_setting_is_live():
    assert PERCEPTION["light_filter"] is True and _ctl().light_filter is True


@pytest.mark.parametrize("kind", ["uneven", "shadow"])
def test_the_mat_gets_evenly_bright(kind):
    ctl, view, even = _views(kind)
    spread = [np.ptp(np.percentile(v.max(axis=2)[_mat(ctl, view)], (5, 95))) for v in (view, even)]
    assert spread[1] < 0.65 * spread[0]


@pytest.mark.parametrize("kind", [None, "uneven", "shadow"])
def test_colours_stay_true(kind):
    ctl, view, even = _views(kind)
    mat = cv2.erode(_mat(ctl, view).astype(np.uint8), np.ones((5, 5))) > 0
    a, b = (cv2.cvtColor(v, cv2.COLOR_BGR2HSV)[mat].astype(int) for v in (view, even))
    hue = (b[:, 0] - a[:, 0] + 90) % 180 - 90
    assert np.percentile(np.abs(hue), 99) <= 2           # of 180
    assert np.percentile(np.abs(b[:, 1] - a[:, 1]), 95) <= 6   # of 255


def test_even_light_is_left_alone_and_the_change_is_limited():
    ctl, view, even = _views()
    assert np.percentile(cv2.absdiff(view, even)[ctl.visible], 95) <= 6
    gain = ctl._light.gain(_views("uneven")[1])
    assert GAIN[0] <= gain.min() and gain.max() <= GAIN[1]


def test_floor_without_a_mat_is_left_alone():
    ctl = _ctl()
    floor = np.full((*ctl.visible.shape, 3), 130, np.uint8)
    assert ctl._light.gain(floor) is None and (ctl._light.apply(floor) == floor).all()


def test_thin_glare_on_a_black_line_is_reduced_and_dash_gaps_stay():
    ctl, view, _ = _views()
    row = int((ctl.far - 30.0) * ctl.s)
    line = view.copy()
    line[row:row + 3] = 25                               # a black line across the view
    line[row:row + 3, 60:150:10] = 170                   # cut by streaks 1 pixel (0.3 cm) wide
    line[row:row + 3, 100:109] = (120, 75, 170)          # a real gap: 3 cm of mat
    out = ctl._light.apply(line)[row + 1].max(axis=1)
    assert out[[60, 70, 80]].max() < 70                  # the line is whole again
    assert out[104] > 110                                # the gap is still a gap


@pytest.mark.parametrize("kind", [None, "uneven", "shadow"])
def test_dashes_are_found_in_any_light(kind):
    ctl = _ctl()
    img = _picture(ctl)
    found = ctl._where_the_line_can_be(ctl.find_dashes(img if kind is None else _lit(img, kind)),
                                       img if kind is None else _lit(img, kind))
    middle = found[np.abs(found[:, 1]) < 2]
    assert len(middle) >= 3


def test_off_means_exactly_as_before():
    """The picture is not filtered, and the switch works from one frame to the next."""
    ctl = _ctl()
    img = _lit(_picture(ctl), "shadow")
    ctl._light.apply = lambda view: pytest.fail("filtered although off")
    ctl.light_filter = False
    ctl(img)
    ctl.light_filter = True
    with pytest.raises(pytest.fail.Exception):
        ctl(img.copy())


def test_the_follower_never_changes_the_recorded_picture():
    ctl = _ctl()
    img = _lit(_picture(ctl), "shadow")
    before = img.copy()
    ctl(img)
    assert (img == before).all()


def test_switch_in_run_car():
    pilot = run_car.Autopilot(run_car.real_lane_follower)
    frame = np.full((360, 640, 3), 120, np.uint8)
    pilot.update(frame, 1, auto=False, limit=20, manual=(50, 0))
    assert pilot.light_filter is True                    # as in tuning.py
    pilot.set_light_filter(False)
    assert pilot.ctl.light_filter is False
    early = run_car.Autopilot(run_car.real_lane_follower)
    early.light_filter = False                           # --no-filter, before any picture
    early.update(frame, 1, auto=False, limit=20, manual=(50, 0))
    assert early.ctl.light_filter is False


def test_comparison_tool(tmp_path):
    import compare_filter
    ctl = _ctl()
    img = _lit(_picture(ctl), "uneven")
    video = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 360))
    for _ in range(6):
        out.write(img)
    out.release()
    r = compare_filter.compare(str(video), out=tmp_path / "runs")
    assert r["frames"] == 6 and r["uneven"][1] < r["uneven"][0]
    assert cv2.VideoCapture(str(r["file"])).get(cv2.CAP_PROP_FRAME_COUNT) == 6
    with pytest.raises(SystemExit):
        compare_filter.find_video("no such race")
