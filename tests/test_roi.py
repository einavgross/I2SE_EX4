"""Region of interest: the algorithm reads only a crop, the overlay is drawn on the full frame.

Checks that the crop's coordinates map back to the full frame exactly, that what is
found inside the ROI is the same as without it, that clutter outside it is ignored, and
that a small ROI still drives safely. Run: python -m pytest -q tests/test_roi.py
"""
import math

import cv2
import numpy as np
import pytest

from car import protocol as P
from controller import LaneFollower
from run_car import LIVE_ROI, real_lane_follower, roi_settings
from sim import RCSim
from test_car import _realistic_sim

FULL = (0.0, 0.0, 1.0, 1.0)


def _frame():
    s = _realistic_sim()
    return s, s.reset()


def test_roi_pixels_map_back_to_the_full_frame():
    full = real_lane_follower(640, 360, P.VIDEO_FPS, roi=FULL)
    roi = real_lane_follower(640, 360, P.VIDEO_FPS, roi=(0.1, 0.6, 0.9, 0.95))
    assert roi.roi_px == (64, 216, 576, 342)
    ground = np.array([[15, -10], [20, 0], [30, 8], [45, -3]], float)
    # The overlay uses the full-frame homography: identical with and without an ROI.
    assert np.allclose(full._ground_to_image(ground), roi._ground_to_image(ground))
    # ground -> ROI pixel -> full-frame pixel is the same point.
    assert np.allclose(roi.roi_to_frame(roi.ground_to_roi(ground)), roi._ground_to_image(ground))
    # The crop is the right slice of the frame.
    frame = np.arange(360 * 640 * 3, dtype=np.uint32).reshape(360, 640, 3)
    assert roi.crop(frame).shape == (126, 512, 3)
    assert (roi.crop(frame)[0, 0] == frame[216, 64]).all()
    # The bird's-eye warp reads the crop at the right place: pixel by pixel.
    for gx, gy in ground:
        col, row = (gy + roi.span) * roi.s, (roi.far - gx) * roi.s   # ground -> bird's-eye pixel
        px = roi.M @ [col, row, 1.0]
        assert np.allclose(roi.roi_to_frame(px[:2] / px[2]), roi._ground_to_image([(gx, gy)])[0])


def test_same_dashes_found_inside_the_roi():
    _, frame = _frame()
    full = real_lane_follower(640, 360, P.VIDEO_FPS, roi=FULL)
    roi = real_lane_follower(640, 360, P.VIDEO_FPS, roi=LIVE_ROI)
    a, b = full.find_dashes(frame), roi.find_dashes(frame)
    assert len(a) >= 3 and len(a) == len(b)
    assert np.abs(np.sort(a, axis=0) - np.sort(b, axis=0)).max() < 0.2      # cm
    assert full.detect(frame) and roi.detect(frame)
    assert np.allclose(full.path, roi.path, atol=0.2)


def test_clutter_outside_the_roi_is_ignored():
    _, frame = _frame()
    top = 0.68                                          # ROI starts below the clutter
    full = real_lane_follower(640, 360, P.VIDEO_FPS, roi=FULL)
    roi = real_lane_follower(640, 360, P.VIDEO_FPS, roi=(0.0, top, 1.0, 1.0))
    clean = len(roi.find_dashes(frame))
    junk = frame.copy()
    y = int(top * 360) - 12                             # dark dash-sized blobs above the ROI
    for x in range(40, 600, 45):
        cv2.ellipse(junk, (x, y), (6, 2), 0, 0, 360, (20, 20, 20), -1)
    assert len(full.find_dashes(junk)) > len(full.find_dashes(frame))   # would have been seen
    assert len(roi.find_dashes(junk)) == clean                           # not with the ROI


def test_overlay_is_full_frame_and_aligned():
    s, frame = _frame()
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS, roi=LIVE_ROI)
    ctl(frame)
    for zoom in (1.0, 2.0):                             # the window shows a resized copy
        img = cv2.resize(frame, None, fx=zoom, fy=zoom)
        out = ctl.annotate(img.copy(), draw_text=False)
        assert out.shape == img.shape                   # not cropped
        x, y = np.round(ctl._ground_to_image(ctl.path[:1])[0] * zoom).astype(int)
        b, g, r = out[y, x].astype(int)                 # a yellow dot at the projected point
        assert g > 200 and r > 200 and b < 80
        # The ROI box is drawn on the full frame, at the ROI's top row.
        y0 = int(round(ctl.roi_px[1] * zoom))
        changed = np.abs(out.astype(int) - img.astype(int)).sum(axis=2) > 30
        assert changed[y0 - 1:y0 + 2].sum() > 0.5 * img.shape[1]
        assert not changed[: y0 - 5 * int(zoom)].any() or ctl.state != "FOLLOW"  # above: untouched


def test_dash_cut_by_the_roi_edge_is_not_a_whole_dash():
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS, roi=(0.0, 0.62, 1.0, 1.0))
    img = np.full((360, 640, 3), 210, np.uint8)
    y0 = ctl.roi_px[1]
    cv2.ellipse(img, (320, y0 + 1), (3, 12), 0, 0, 360, (20, 20, 20), -1)   # half above the ROI
    ctl.find_dashes(img)
    assert ctl.partial                                  # only cut-off pieces in view


def test_small_roi_pulls_the_look_ahead_in():
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS, roi=(0.0, 0.8, 1.0, 1.0))
    assert ctl.roi_far < 25 and ctl.lookahead <= 0.85 * ctl.roi_far + 1e-9 and ctl.roi_notes
    assert ctl.start_max <= ctl.roi_far
    default = real_lane_follower(640, 360, P.VIDEO_FPS)
    assert not default.roi_notes and default.lookahead == 22.0      # the default ROI costs nothing


@pytest.mark.parametrize("roi_y", [(0.55, 1.0), (0.62, 0.97)])
def test_roi_settings_still_stay_on_track(roi_y):
    """Closed loop on the realistic simulator with the ROI, including a camera blackout."""
    s = _realistic_sim()
    t = s.track
    frame = s.reset()
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS, roi=(0.0, roi_y[0], 1.0, roi_y[1]))
    ctl.max_speed, ctl.min_speed = 25, 20
    wheels = []
    F = P.VIDEO_FPS
    for i in range(20 * F):
        seen = np.full_like(frame, 128) if 8 * F <= i < 8.4 * F else frame   # 0.4 s blind
        wheel, speed = ctl(seen)
        wheels.append(wheel)
        frame, info = s.step(wheel, speed)
        assert speed > 0                                # never stops
    assert info["off_track_events"] == 0 and info["laps"] >= 1
    # LOST <-> FOLLOW: the wheel never jumps more than the rate limit allows.
    follow = np.abs(np.diff(wheels))
    assert follow.max() <= max(300 / F, ctl.side_wheel) + 1e-6


def test_roi_from_command_line_environment_and_default():
    assert roi_settings() == LIVE_ROI
    assert roi_settings(env={"CAR_ROI_Y": "0.6,0.9"}) == (0.0, 0.6, 1.0, 0.9)
    assert roi_settings(roi_y="0.5,1", env={"CAR_ROI_Y": "0.6,0.9"}) == (0.0, 0.5, 1.0, 1.0)
    assert roi_settings(roi_x="0.1,0.9", env={}) == (0.1, LIVE_ROI[1], 0.9, LIVE_ROI[3])
    for bad in ("0.9,0.5", "1", "a,b", "-0.1,0.5"):
        with pytest.raises(ValueError):
            roi_settings(roi_y=bad, env={})
    with pytest.raises(ValueError):
        LaneFollower(roi=(0, 0.5, 1, 0.5))


def test_simulator_keeps_the_full_frame_by_default():
    sim = RCSim("default")
    ctl = LaneFollower(sim.camera.p)
    assert ctl.roi_is_full and ctl.roi_px == (0, 0, sim.camera.p.width, sim.camera.p.height)
    assert not ctl.roi_notes
