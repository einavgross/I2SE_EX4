"""Checks for the real-car link, using the fake car. Run: python -m pytest -q"""
import time

import numpy as np
import pytest

from car import CarLink
from car import protocol as P
from car.fake import IP, FakeCar
from run_car import Throttle


def wait_for(condition, seconds=8.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_neutral_packet_matches_capture():
    # Sent by the original phone app (CAR.pcap in SnoopGER/wltoys-fpv-cockpit)
    assert P.drive_packet().hex() == "ca47d500000000006680808000008099"


@pytest.mark.parametrize("wheel, speed, steer, throttle", [
    (0, 0, 1, 128), (100, 0, 255, 128), (50, 100, 128, 255), (50, -100, 128, 1), (500, 500, 255, 255)])
def test_drive_directions_and_limits(wheel, speed, steer, throttle):
    packet = P.drive_packet(wheel, speed)
    assert (packet[9], packet[10]) == (steer, throttle)
    assert P.parse_drive(packet) is not None


def test_frame_assembly_reordered_and_lost_pieces():
    frame = bytes(range(256)) * 20
    pieces = P.split_frame(frame, 7)
    asm = P.FrameAssembler()
    out = [asm.feed(p) for p in reversed(pieces)]
    assert out[-1] == frame and not any(out[:-1])
    for p in P.split_frame(frame, 8)[1:]:           # one piece lost: no frame comes out
        assert asm.feed(p) is None
    assert [asm.feed(p) for p in P.split_frame(frame, 9)][-1] == frame
    assert asm.dropped == 1
    assert asm.feed(b"junk") is None and asm.feed(b"x" * 100) is None


def test_detect_codec():
    assert P.detect_codec(b"\0\0\0\1\x67abc") == "h264"
    assert P.detect_codec(b"\0\0\0\1\x40\x01abc") == "hevc"
    assert P.detect_codec(b"\0\0\0\1\x41abc") is None       # not a keyframe


def test_throttle_keeps_speed_and_stops_before_reverse():
    t = Throttle()

    def hold(up, down, seconds, limit=30):
        for _ in range(round(seconds * 50)):
            t.update(up, down, limit, 0.02)
        return t.speed

    assert hold(1, 0, 0.5) == pytest.approx(20)
    assert hold(0, 0, 2) == pytest.approx(20)       # released: speed is kept
    assert hold(1, 0, 2) == 30                      # speed limit
    assert hold(0, 0, 0.1, limit=10) == 10          # lowering the limit slows the car
    assert hold(0, 1, 2) == 0                       # DOWN brakes to 0 and stays there
    hold(0, 0, 0.1)
    assert hold(0, 1, 0.5) == pytest.approx(-20)    # pressed again: reverse
    assert hold(1, 0, 2) == 0                       # UP brakes the reverse to 0
    hold(0, 0, 0.1)
    assert hold(1, 0, 0.5) == pytest.approx(20)


def test_link_video_drive_and_watchdog():
    fake = FakeCar(hello_port=43459, drive_port=43458, video_port=41234)
    link = CarLink(IP, **fake.ports, rtsp=False).start()    # started before the car exists
    try:
        time.sleep(0.5)
        assert not link.connected and link.latest()[0] is None
        fake.start()
        assert wait_for(lambda: link.has_video), "no video"
        assert link.codec == "h264" and link.latest()[0].shape == (480, 640, 3)

        def driving():
            link.drive(70, 40)
            return fake.command[0] == pytest.approx(70, abs=1) and fake.command[1] == pytest.approx(40, abs=1)
        assert wait_for(driving), "command did not arrive"
        assert wait_for(lambda: fake.command == (50, 0, 0), 1.0), "car must stop when commands stop"

        assert wait_for(driving)
        link.close()
        assert wait_for(lambda: fake.command == (50, 0, 0), 1.0), "car must stop on close"
        assert fake.bad_packets == 0
    finally:
        link.close()
        fake.close()


def test_autopilot_drives_by_the_lane_and_stays_under_the_limit():
    import cv2
    import numpy as np
    from run_car import Autopilot, demo_lane_follower
    from sim import RCSim
    sim = RCSim("default", fps=P.VIDEO_FPS)
    pilot = Autopilot(demo_lane_follower)
    frame = sim.reset()
    for number in range(10 * P.VIDEO_FPS):
        big = cv2.resize(frame, (640, 480))             # what the fake car sends
        wheel, speed = pilot.update(big, number, auto=True, limit=20, manual=(0, 99))
        assert speed <= 20
        frame, info = sim.step(wheel, speed)
    assert info["off_track_events"] == 0 and info["progress"] > 0.25
    assert pilot.state == "FOLLOW" and pilot.ctl.limits["left"] is not None

    # Manual: the manual command passes through; the same frame is not processed twice.
    assert pilot.update(big, number, auto=False, limit=20, manual=(30, -50)) == (30, -50)
    assert pilot.update(None, number + 1, auto=False, limit=20, manual=(40, 10)) == (40, 10)


def _realistic_sim():
    """A simulated car like the real one (races of 2026-12-16): low camera, pink mat,
    18 cm lane, dashes every 6 cm, 0.25 s delay, ~45 cm/s at 30 %."""
    import json
    from sim import CarParams, RCSim, Track
    from sim.camera import CameraParams
    from sim.track import TRACKS_DIR
    cfg = json.load(open(TRACKS_DIR / "default.json"))
    track = Track({**cfg, "lane_width_cm": 18, "mat_color": [180, 120, 230], "guide_dash_cm": [3, 3]})
    camera = CameraParams(width=640, height=360, hfov_deg=120, height_cm=6, pitch_deg=-1.5,
                          forward_cm=6, blur=3, noise_std=3)
    return RCSim(track, car=CarParams(max_speed_cms=200, latency_s=0.25), camera=camera, fps=P.VIDEO_FPS)


@pytest.mark.parametrize("shift_cm, yaw_deg", [(0, 0), (5, 30), (-5, -30)])
def test_real_car_settings_stay_on_track(shift_cm, yaw_deg):
    """The live settings, 1 deg off in tilt, at 30 % (faster than the default 20 %)."""
    import math
    from run_car import CURVE_SPEED, real_lane_follower
    s = _realistic_sim()
    t = s.track
    x, y = t.center[0] + shift_cm * t.right[0]
    frame = s.reset((x, y, math.atan2(t.tangent[0][1], t.tangent[0][0]) + math.radians(yaw_deg)))
    s.camera.p.pitch_deg = -0.5                         # the real tilt is only known to ~1 deg
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.max_speed, ctl.min_speed = 30, 30 * CURVE_SPEED
    for _ in range(20 * P.VIDEO_FPS):
        wheel, speed = ctl(frame)
        frame, info = s.step(wheel, speed)
    assert info["off_track_events"] == 0 and info["laps"] >= 1


def test_real_car_settings_wheel_rate_and_search_when_lost():
    import numpy as np
    from run_car import real_lane_follower
    s = _realistic_sim()
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.max_speed = ctl.min_speed = 20
    frame = s.reset()
    wheels = []
    for _ in range(2 * P.VIDEO_FPS):
        wheel, speed = ctl(frame)
        wheels.append(wheel)
        frame, _ = s.step(wheel, speed)
    assert max(np.abs(np.diff(wheels))) <= 300 / P.VIDEO_FPS + 1e-6     # at most 300 %/s
    assert speed > 0 and ctl.state == "FOLLOW"

    side = ctl.last_side
    blank = np.full_like(frame, 128)                    # the line is gone (off the mat)
    states = []
    for _ in range(60 * P.VIDEO_FPS):                   # a minute: it never gives up
        wheel, speed = ctl(blank)
        states.append(ctl.state)
        assert speed > 0                                # never stops
    assert states[P.VIDEO_FPS] == "SEARCH: last side"   # first toward where the line was
    assert "SEARCH: scanning" in states and not any("FAILED" in s for s in states)
    assert ctl.uturn is None and not ctl.memory         # no dead reckoning on the real car
    assert side in (-1.0, 1.0)


@pytest.mark.parametrize("shift_cm, yaw_deg", [(0, 70), (0, -70), (4, 50), (-4, -50)])
def test_real_car_settings_find_the_line_again(shift_cm, yaw_deg):
    """In the lane but facing away from the line: it searches and follows again."""
    import math
    from run_car import real_lane_follower
    s = _realistic_sim()
    t = s.track
    x, y = t.center[0] + shift_cm * t.right[0]
    frame = s.reset((x, y, math.atan2(t.tangent[0][1], t.tangent[0][0]) + math.radians(yaw_deg)))
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.max_speed, ctl.min_speed = 20, 16
    for _ in range(30 * P.VIDEO_FPS):
        wheel, speed = ctl(frame)
        frame, info = s.step(wheel, speed)
    assert ctl.state.startswith("FOLLOW") and abs(info["lateral_offset_cm"]) < 9


@pytest.mark.parametrize("shift_cm", [25, -25])
def test_real_car_outside_the_lane_never_crosses_a_limit(shift_cm):
    """Put down outside the lane (beyond a limit line): the limit lines are walls, from
    either side - it keeps moving along the track but never drives across one."""
    import math
    from run_car import real_lane_follower
    s = _realistic_sim()
    t = s.track
    x, y = t.center[0] + shift_cm * t.right[0]
    frame = s.reset((x, y, math.atan2(t.tangent[0][1], t.tangent[0][0])))
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.max_speed, ctl.min_speed = 20, 16
    lats = []
    for _ in range(20 * P.VIDEO_FPS):
        wheel, speed = ctl(frame)
        frame, info = s.step(wheel, speed)
        lats.append(info["lateral_offset_cm"])
        assert speed > 0
    lats = np.array(lats)
    assert (np.sign(lats) == np.sign(shift_cm)).all() and (np.abs(lats) > 9 + 1.0).all()


def test_lone_dark_blob_is_not_followed():
    import numpy as np
    from run_car import real_lane_follower
    s = _realistic_sim()
    frame = s.reset()
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    assert ctl.detect(frame) and len(ctl.path) >= 2     # the real dashed line: followed
    one = ctl.dashes[:1]
    ctl.find_dashes = lambda f: one                     # only one dash-like blob in view
    ctl.path = None
    assert not ctl.detect(frame)



def test_lap_timer_counts_laps_and_times():
    from run_car import LapTimer, fmt_time
    t = LapTimer()
    assert t.elapsed(5.0) == 0 and t.lap(5.0) is None and t.running   # L before the start: starts it
    t.reset()
    t.go(10.0)
    assert t.lap(40.5) == 30.5 and t.lap(65.0) == 24.5
    assert len(t.laps) == 2 and t.best == 24.5 and t.last == 24.5
    assert t.elapsed(70.0) == 60.0 and t.current(70.0) == 5.0
    t.stop(70.0)
    assert t.elapsed(99.0) == 60.0 and not t.running                  # frozen at the end
    assert fmt_time(83.456) == "1:23.46" and fmt_time(None) == "-"
    assert t.lines(70.0)[0] == "TIME 1:00.00"
    import numpy as np
    img = np.zeros((360, 640, 3), np.uint8)
    t.draw(img, 70.0)
    assert img[:, 320:].any() and not img[:, :200].any()             # top right


def test_race_saves_laps_and_timer_runs_with_the_race(tmp_path):
    import csv
    import cv2
    from run_car import Autopilot, demo_lane_follower
    from sim import RCSim
    sim = RCSim("default", fps=P.VIDEO_FPS)
    pilot = Autopilot(demo_lane_follower, races_dir=tmp_path)
    frame = sim.reset()
    pilot.start()
    assert pilot.timer.running and pilot.in_race
    for number in range(30):
        wheel, speed = pilot.update(cv2.resize(frame, (640, 480)), number, True, 20, (50, 0))
        frame, _ = sim.step(wheel, speed)
        if number in (10, 20):
            pilot.timer.lap(time.monotonic())
    pilot.update(None, 30, False, 20, (50, 0))          # TAB off: the race ends
    assert not pilot.timer.running and len(pilot.timer.laps) == 2
    race = next(tmp_path.iterdir())
    rows = list(csv.reader(open(race / "laps.csv")))
    assert rows[0] == ["lap", "lap_time", "total_time"] and len(rows) == 3
    # Manual driving: the clock is not stopped by the manual frames.
    pilot.timer.reset()
    pilot.timer.go(time.monotonic())
    pilot.update(None, 31, False, 20, (50, 30))
    assert pilot.timer.running


def test_wheel_slew_is_clamped_every_frame_in_every_state():
    import numpy as np
    from run_car import WHEEL_STEP, real_lane_follower
    s = _realistic_sim()
    frame = s.reset()
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.max_speed, ctl.min_speed = 25, 20
    blank = np.full_like(frame, 128)
    wheels, states = [], set()
    for i in range(20 * P.VIDEO_FPS):                   # following, then lost (search), then back
        seen = blank if 5 * P.VIDEO_FPS <= i < 7 * P.VIDEO_FPS else frame
        wheel, speed = ctl(seen)
        wheels.append(wheel)
        states.add(ctl.state.split(":")[0])
        frame, _ = s.step(wheel, speed)
    assert {"FOLLOW", "SEARCH"} <= states
    assert np.abs(np.diff(wheels)).max() <= 2 * WHEEL_STEP + 1e-6    # 2x only when guarded
    assert np.abs(np.diff(wheels)).max() > 0


def test_speed_drops_with_steering_and_curve_but_keeps_moving():
    from run_car import MIN_MOVE_SPEED, SPEED_DEADBAND, TURN_SLOW, real_lane_follower
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.max_speed = 20.0
    ctl.last_cmd = (50.0, 20.0)
    ctl.path_turn = 0.0
    assert ctl._smooth(50.0, 20.0) == (50.0, 20.0)                     # straight: full speed
    ctl.last_cmd = (100.0, 20.0)
    w, v = ctl._smooth(100.0, 20.0)                                    # full lock
    assert w == 100.0 and abs(v - max(SPEED_DEADBAND + 10 * (1 - TURN_SLOW), MIN_MOVE_SPEED)) < 1e-9
    ctl.last_cmd = (50.0, 20.0)
    w, v = ctl._smooth(100.0, 20.0)                                    # wanted: slows at once
    assert w == 58.0 and v < 20.0
    ctl.path_turn = ctl.slow_turn                                      # sharp curve ahead
    assert ctl._smooth(50.0, 20.0)[1] < 20.0
    ctl.max_speed = 35.0
    ctl.last_cmd = (0.0, 35.0)
    ctl.path_turn = 0.0
    assert ctl._smooth(0.0, 35.0)[1] < 20.0                            # fast limit: much slower
    assert ctl._smooth(0.0, 0.0)[1] == 0.0                             # a stop stays a stop
