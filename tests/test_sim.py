"""Basic checks for the simulator. Run: python -m pytest -q"""
import numpy as np
import pytest

from controller import LaneFollower
from sim import Car, CarParams, RCSim, Track


@pytest.fixture(scope="module")
def sim():
    return RCSim("default")


def test_frame_shape(sim):
    frame = sim.reset()
    assert frame.shape == (240, 320, 3) and frame.dtype == np.uint8


def test_car_straight_and_no_reverse():
    car = Car(CarParams(latency_s=0))
    car.reset(0, 0, 0)
    for _ in range(30):
        car.step(50, 100, 1 / 30)
    assert car.x > 50 and abs(car.y) < 1e-6
    car.step(50, 0, 5.0)        # speed 0 -> stops, never goes backwards
    x = car.x
    car.step(50, 0, 1.0)
    assert car.x == pytest.approx(x, abs=1e-3)


def test_right_wheel_turns_right():
    car = Car(CarParams(latency_s=0))
    car.reset(0, 0, 0)
    for _ in range(15):
        car.step(80, 60, 1 / 30)
    assert car.heading > 0      # y points down, so right turn = heading increases


def test_tracks_load():
    for name in ["default", "oval"]:
        t = Track.load(name)
        assert t.length > 100 and t.image.ndim == 3


def _middle_dark(im):
    """Dark pixels near the image center (where the dashed middle line is)."""
    h, w = im.shape[:2]
    return (im[h // 2:, w // 2 - 20:w // 2 + 20].mean(axis=2) < 80).sum()


def test_dashed_middle_line_is_on_the_mat_by_default(sim):
    assert _middle_dark(sim.reset()) > 50       # the controller's frame shows it


def test_display_only_guide_keeps_controller_frame_clean():
    import json
    from sim.track import TRACKS_DIR
    cfg = json.load(open(TRACKS_DIR / "default.json"))
    s = RCSim(Track({**cfg, "center_line_on_mat": False}))
    frame = s.reset()
    assert _middle_dark(s.view(guide=True)) > 50 and _middle_dark(frame) == 0


def test_manual_driver_springs_back_and_keeps_speed():
    from run_sim import ManualDriver
    d = ManualDriver()
    for _ in range(10):
        d.update(0, 1, 1, 0, 1 / 30)          # hold RIGHT + UP
    assert d.wheel > 50 and d.speed > 0
    speed = d.speed
    for _ in range(30):
        d.update(0, 0, 0, 0, 1 / 30)          # release everything
    assert d.wheel == 50 and d.speed == speed


@pytest.mark.parametrize("track", ["default", "oval"])
@pytest.mark.parametrize("shift_cm, yaw_deg", [(0, 0), (8, 0), (-8, 0), (6, 15)])
def test_autonomous_follows_dashed_line_from_off_center_start(track, shift_cm, yaw_deg):
    """Start on the line, or pushed toward an edge (where an edge-follower would lock on).
    Run fast (85 %, 45 % in curves) to stress the controller."""
    s = RCSim(track)
    t = s.track
    x, y = t.center[0] + shift_cm * t.right[0]
    heading = np.arctan2(t.tangent[0][1], t.tangent[0][0]) + np.radians(yaw_deg)
    ctl = LaneFollower(s.camera.p, max_speed=85, min_speed=45)
    frame = s.reset((x, y, heading))
    offsets = []
    for _ in range(15 * s.fps):                 # 15 s: at least 2 laps (pass = 1 lap < 60 s)
        frame, info = s.step(*ctl(frame))
        offsets.append(abs(info["lateral_offset_cm"]))
    assert info["laps"] >= 2 and info["off_track_events"] == 0
    assert max(offsets[3 * s.fps:]) < 8         # back on the dashed line after 3 s


@pytest.mark.parametrize("track", ["default", "oval"])
def test_default_speed_30_percent_passes_one_lap_under_a_minute(track):
    s = RCSim(track)
    ctl = LaneFollower(s.camera.p)              # default settings
    frame = s.reset()
    speeds = []
    for _ in range(60 * s.fps):
        wheel, speed = ctl(frame)
        speeds.append(speed)
        frame, info = s.step(wheel, speed)
        if info["laps"] >= 1:
            break
    assert info["laps"] >= 1 and info["off_track_events"] == 0
    assert max(speeds) == 30


def test_controller_outputs_in_range_and_stops_when_lane_lost(sim):
    ctl = LaneFollower(sim.camera.p)
    wheel, speed = ctl(sim.reset())
    assert 0 <= wheel <= 100 and 0 < speed <= 100
    blank = np.full_like(sim.frame, 235)        # white mat, no lines at all
    for _ in range(sim.fps):                    # 1 s without a lane
        wheel, speed = ctl(blank)
    assert speed == 0


def test_overlay_draws_yellow_center_line(sim):
    ctl = LaneFollower(sim.camera.p)
    frame = sim.reset()
    ctl(frame)
    out = ctl.annotate(frame.copy())
    yellow = (out[..., 2] > 200) & (out[..., 1] > 200) & (out[..., 0] < 80)
    assert yellow.sum() > 100


def test_recording_writes_one_csv_row_per_frame(tmp_path):
    import csv
    from run_sim import Recorder, run_headless
    s = RCSim("oval")
    rec = Recorder(s.fps, (s.camera.p.width, s.camera.p.height), root=tmp_path)
    run_headless(s, LaneFollower(s.camera.p), 2, rec)
    rec.close()
    rows = list(csv.reader(open(rec.dir / "commands.csv")))
    assert rows[0] == ["time", "frame", "wheel", "speed"]
    assert len(rows) == 1 + 2 * s.fps
    assert [int(r[1]) for r in rows[1:4]] == [0, 1, 2]
    assert (rec.dir / "original.mp4").stat().st_size > 0 and (rec.dir / "overlay.mp4").stat().st_size > 0
