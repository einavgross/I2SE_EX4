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


def test_lost_line_searches_then_stops_after_timeout(sim):
    ctl = LaneFollower(sim.camera.p, search_timeout_s=2.0)
    wheel, speed = ctl(sim.reset())
    assert 0 <= wheel <= 100 and 0 < speed <= 100
    blank = np.full_like(sim.frame, 235)        # white mat, no lines anywhere
    states = set()
    for _ in range(3 * sim.fps):
        wheel, speed = ctl(blank)
        states.add(ctl.state)
    assert any(s.startswith("SEARCH") for s in states)   # it searched (moving) first...
    assert speed == 0 and ctl.state.startswith("SEARCH FAILED")   # ...then stopped safely


def test_pushed_off_by_hand_goes_back_and_keeps_race_direction():
    """Manual: drive off the track (the controller only watches), then autonomous again."""
    s = RCSim("default")
    ctl = LaneFollower(s.camera.p)
    frame = s.reset()
    for _ in range(3 * s.fps):                  # racing autonomously
        frame, _ = s.step(*ctl(frame))
    for _ in range(2 * s.fps):                  # by hand: hard left, far off the track
        ctl.see(frame)
        ctl.commanded(25, 40)
        frame, info = s.step(25, 40)
    assert abs(info["lateral_offset_cm"]) > 30
    ctl.resume()                                # TAB -> autonomous
    for _ in range(10 * s.fps):                 # search and get back on the line
        frame, info = s.step(*ctl(frame))
    assert ctl.state == "FOLLOW" and abs(info["lateral_offset_cm"]) < 8
    p0, off0 = info["progress"], info["off_track_events"]
    for _ in range(20 * s.fps):
        frame, info = s.step(*ctl(frame))
    assert info["progress"] - p0 > 0.8          # same direction as before, ~1 lap
    assert info["off_track_events"] == off0     # and it stays in the lane


def test_without_memory_finds_the_line_from_the_infield():
    s = RCSim("default")
    m = s.track.margin
    ctl = LaneFollower(s.camera.p)              # fresh: no memory, must search
    frame = s.reset((m + 100, m + 70, -np.pi / 2))
    states = set()
    for _ in range(15 * s.fps):
        frame, info = s.step(*ctl(frame))
        states.add(ctl.state)
    assert "SEARCH: scanning" in states or "SEARCH: limit lines" in states
    assert ctl.state == "FOLLOW" and abs(info["lateral_offset_cm"]) < 8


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


def test_ego_motion_measures_wheel_and_speed():
    """Wheel % and Speed % measured from the camera frames match what the sim car does."""
    from controller.ego_motion import EgoMotion
    sim = RCSim("default")
    ctl = LaneFollower(sim.camera.p, max_speed=85, min_speed=30)
    em = EgoMotion(sim.camera.p, fps=30)
    frame = sim.reset()
    assert em.update(frame) == 0 and em.speed_percent() == 0          # standing still
    werr, serr = [], []
    for i in range(300):
        wheel, _ = ctl(frame)
        frame, info = sim.step(wheel, 30 if i < 150 else 70)
        em.update(frame)
        if i % 150 > 30:                                              # after speed changes settle
            werr.append(em.wheel_percent() - (50 + 50 * np.degrees(sim.car.steer) / 30))
            serr.append(em.speed_percent() - (10 + 90 * info["velocity_cms"] / 120))
    assert np.median(np.abs(werr)) < 8 and np.median(np.abs(serr)) < 5


VIDEO = __import__("pathlib").Path(__file__).resolve().parent.parent / "vids" / "7.mp4"


@pytest.mark.skipif(not VIDEO.exists(), reason="vids/7.mp4 not available")
def test_real_video_overlay_and_csv(tmp_path):
    import csv
    import cv2
    from run_video import process
    out = process(VIDEO, tmp_path, show=False)
    n = int(cv2.VideoCapture(str(VIDEO)).get(cv2.CAP_PROP_FRAME_COUNT))
    rows = list(csv.reader(open(out / "commands.csv")))
    assert rows[0] == ["time", "frame", "wheel", "speed"] and len(rows) == 1 + n
    assert all(0 <= float(r[2]) <= 100 and 0 <= float(r[3]) <= 100 for r in rows[1:])
    assert int(cv2.VideoCapture(str(out / "overlay_7.mp4")).get(cv2.CAP_PROP_FRAME_COUNT)) == n
    assert (out / "original.mp4").stat().st_size == VIDEO.stat().st_size
    measured = list(csv.reader(open(out / "measured.csv")))
    assert len(measured) == len(rows) and measured != rows


def test_recorded_video_shows_the_required_controls(tmp_path):
    """run_video.py gives our controller's commands, not what the car in the video did. The
    car in this video stands still beside the line on a white mat: steer back to it."""
    import csv
    import cv2
    from run_video import SPEED_LIMIT, make_camera, process
    for right_of_line in (True, False):
        frame = np.full((478, 848, 3), 235, np.uint8)
        cam = LaneFollower(make_camera(848, 478))
        side = -5.0 if right_of_line else 5.0
        for fwd in np.arange(14.0, 45.0, 5.0):
            box = [(fwd, side - 0.5), (fwd + 2.5, side - 0.5), (fwd + 2.5, side + 0.5), (fwd, side + 0.5)]
            cv2.fillPoly(frame, [np.round(cam._ground_to_image(box)).astype(np.int32)], (15, 15, 15))
        path = tmp_path / f"beside_{right_of_line}.mp4"
        video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (848, 478))
        for _ in range(25):
            video.write(frame)
        video.release()
        out = process(path, tmp_path / "out", show=False)
        last = list(csv.DictReader(open(out / "commands.csv")))[-1]
        assert (float(last["wheel"]) < 45) if right_of_line else (float(last["wheel"]) > 45)
        assert 0 < float(last["speed"]) <= SPEED_LIMIT
        assert float(list(csv.DictReader(open(out / "measured.csv")))[-1]["speed"]) == 0


@pytest.mark.parametrize("track", ["default", "oval"])
def test_finds_left_and_right_limits(track):
    """The solid lines: on the correct side, ~half a lane from the car; lane width learned."""
    s = RCSim(track)
    ctl = LaneFollower(s.camera.p, lane_width_cm=18)     # start from a wrong lane width
    frame = s.reset()
    errors = {"left": [], "right": []}
    for _ in range(10 * s.fps):
        wheel, speed = ctl(frame)
        offset = s.info()["lateral_offset_cm"]
        for side, sign in (("left", -1), ("right", 1)):
            line = ctl.limits[side]
            assert line is not None
            near = line[np.argmin(np.hypot(line[:, 0], line[:, 1]))]
            errors[side].append(near[1] - (sign * s.track.lane_width / 2 - offset))
        frame, _ = s.step(wheel, speed)
    for e in errors.values():
        assert np.median(np.abs(e)) < 2.5
    assert abs(ctl.lane_width - s.track.lane_width) < 3


def test_follows_limits_while_dashes_are_missing_then_searches():
    """Dashes gone for 1 s (e.g. glare): keep the lane between the limits. Gone for good:
    after limit_hold_s the limits are no longer trusted (from off the track a line can't
    be told left from right)."""
    import json
    from sim.track import TRACKS_DIR
    cfg = json.load(open(TRACKS_DIR / "default.json"))
    s, s_plain = RCSim("default"), RCSim(Track({**cfg, "center_line_on_mat": False}))
    ctl = LaneFollower(s.camera.p)
    frame = s.reset()
    s_plain.reset()
    states, offsets = [], []
    for i in range(6 * s.fps):
        wheel, speed = ctl(frame)
        states.append(ctl.state)
        offsets.append(abs(s.info()["lateral_offset_cm"]))
        frame, info = s.step(wheel, speed)
        plain, _ = s_plain.step(wheel, speed)
        if 2 * s.fps <= i < 3 * s.fps:                  # dashes missing for 1 s
            frame = plain
    gap = states[2 * s.fps + 1:3 * s.fps + 1]
    assert gap.count("FOLLOW LIMITS") > 0.9 * len(gap)
    assert max(offsets) < 6 and info["off_track_events"] == 0
    assert states[-1] == "FOLLOW"

    for _ in range(3 * s.fps):                          # dashes gone for good
        s_plain.step(*ctl(s_plain.frame))
    assert ctl.state != "FOLLOW LIMITS" and ctl.limits == {"left": None, "right": None}


def test_overlay_draws_left_blue_and_right_red_limits(sim):
    ctl = LaneFollower(sim.camera.p)
    frame = sim.reset()
    ctl(frame)
    out = ctl.annotate(frame.copy(), draw_text=False)
    blue = (out[..., 0] > 200) & (out[..., 2] < 100)
    red = (out[..., 2] > 200) & (out[..., 0] < 100) & (out[..., 1] < 100)
    assert blue.sum() > 30 and red.sum() > 30
    rows = [r for r in range(out.shape[0]) if blue[r].any() and red[r].any()]
    assert len(rows) > 10                               # on every row: blue left of red
    assert all(np.flatnonzero(blue[r]).max() < np.flatnonzero(red[r]).min() for r in rows)


def test_race_is_saved_with_overlay_and_commands(tmp_path):
    """Every autonomous run (TAB on until it ends) is saved: video, overlay, commands."""
    import csv
    import cv2
    from run_car import Autopilot, demo_lane_follower
    s = RCSim("default", fps=25)
    pilot = Autopilot(demo_lane_follower, races_dir=tmp_path)
    frame, number = s.reset(), 0

    def drive(seconds, auto):
        nonlocal frame, number
        for _ in range(int(seconds * 25)):
            wheel, speed = pilot.update(cv2.resize(frame, (640, 480)), number, auto, 30, (50, 0))
            frame, _ = s.step(wheel, speed)
            number += 1

    drive(0.5, auto=False)                              # manual: no race
    assert not list(tmp_path.iterdir())
    pilot.start()
    drive(2, auto=True)                                 # race 1
    drive(0.5, auto=False)                              # auto off: race 1 is saved
    pilot.start()
    drive(1, auto=True)                                 # race 2, ended by quitting
    pilot.end_race()

    races = sorted(tmp_path.iterdir())
    assert len(races) == 2
    for race, frames in zip(races, (50, 25)):
        rows = list(csv.reader(open(race / "commands.csv")))
        assert rows[0] == ["time", "frame", "wheel", "speed"] and len(rows) == 1 + frames
        assert [int(r[1]) for r in rows[1:]] == list(range(frames))
        assert all(0 <= float(r[3]) <= 30 for r in rows[1:])
        for video in ("original.mp4", "overlay.mp4"):
            cap = cv2.VideoCapture(str(race / video))
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == frames
            assert (cap.get(3), cap.get(4)) == (640, 480)
        ok, over = cv2.VideoCapture(str(race / "overlay.mp4")).read()
        assert ok and ((over[..., 2] > 200) & (over[..., 1] > 200) & (over[..., 0] < 80)).sum() > 50   # yellow
