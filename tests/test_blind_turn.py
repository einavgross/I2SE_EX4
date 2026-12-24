"""A line lost in a U-turn: the car finishes the turn blind, limited by how far it has really
turned, not by time (races 2026-12-23 22:29, 23:13, 23:14: a slow car was stopped mid-turn)."""
import json
import math

import cv2
import numpy as np
import pytest

from car import protocol as P
from controller.tuning import RECOVERY
from controller.turn_meter import WIDTH, TurnMeter
from run_car import CURVE_SPEED, real_lane_follower
from sim import CarParams, RCSim, Track
from sim.camera import CameraParams
from sim.track import TRACKS_DIR

MAT = (180, 120, 230)
NORMAL, SLOW = 200, 100             # cm/s at 100 %: as usual, and with a weak battery


def _u_turn_sim(max_speed_cms, hidden, right=True, room=True):
    """Two straights joined by U-turns (14 cm radius), like the real car's camera, in a room
    with a pattern on the walls. The lines are hidden while the car is between hidden[0]
    and hidden[1] degrees into a U-turn, as when they leave the narrow view."""
    r, x0, x1, y = 14, 50, 150, 75
    arc = np.linspace(0, math.pi, 9)[:-1]
    pts = [(x, y - r) for x in range(x0, x1, 10)]
    pts += [(x1 + r * math.sin(a), y - r * math.cos(a)) for a in arc]
    pts += [(x, y + r) for x in range(x1, x0, -10)]
    pts += [(x0 - r * math.sin(a), y + r * math.cos(a)) for a in arc]
    pts = pts[2:] + pts[:2]
    if not right:
        pts = [(px, 150 - py) for px, py in pts]
    cfg = json.load(open(TRACKS_DIR / "default.json"))
    cfg.update(centerline=[[float(a), float(b)] for a, b in pts], lane_width_cm=18,
               mat_color=list(MAT), guide_dash_cm=[3, 3])
    camera = CameraParams(width=640, height=360, hfov_deg=120, height_cm=6, pitch_deg=-1.5,
                          forward_cm=6, blur=3, noise_std=3)
    s = RCSim(Track(cfg), car=CarParams(max_speed_cms=max_speed_cms, latency_s=0.25),
              camera=camera, fps=P.VIDEO_FPS)
    bare = s.track.image.copy()                         # the mat without its lines
    dark = cv2.dilate((cv2.cvtColor(bare, cv2.COLOR_BGR2GRAY) < 50).astype(np.uint8), np.ones((5, 5)))
    bare[dark > 0] = MAT
    walls = np.random.default_rng(0).integers(60, 220, (12, 120, 3), np.uint8)
    walls = cv2.resize(walls, (3600, 400), interpolation=cv2.INTER_NEAREST)
    f = 320 / math.tan(math.radians(60))
    column = np.degrees(np.arctan((np.arange(640) - 320) / f))
    start = math.atan2(s.track.tangent[0][1], s.track.tangent[0][0])
    render = s.camera.render

    def view(image, x, y, heading, ppcm):
        if room:
            cols = ((math.degrees(heading) + column) * 10).astype(int) % 3600
            s.camera.backdrop = walls[:s.camera.sky_rows][:, cols]
        into = math.degrees(heading - start) * (1 if right else -1) % 180
        return render(bare if hidden[0] <= into <= hidden[1] else image, x, y, heading, ppcm)

    s.camera.render = view
    return s


def _drive(s, seconds, **settings):
    """Drive at 20 %; stops early when the car has stood still for 1.5 s."""
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.log_events = False
    for k, v in settings.items():
        setattr(ctl, k, v)
    ctl.max_speed, ctl.min_speed = 20, 20 * CURVE_SPEED
    frame, still, most, info = s.reset(), 0, 0.0, None
    for _ in range(int(seconds * P.VIDEO_FPS)):
        wheel, speed = ctl(frame)
        frame, info = s.step(wheel, speed)
        still = still + 1 if speed == 0 else 0
        most = max(most, abs(ctl.blind_deg))
        if still > 1.5 * P.VIDEO_FPS:
            break
    return ctl, info, still > 0, most


def test_setting_is_live():
    assert RECOVERY["blind_turn_deg"] == 120.0
    assert real_lane_follower(640, 360, 25).blind_turn == 120.0


@pytest.mark.parametrize("step", [-6.0, 0.0, 3.0])
def test_turn_meter_measures_the_turn(step):
    walls = cv2.resize(np.random.default_rng(1).integers(60, 220, (12, 120), np.uint8), (3600, 400),
                       interpolation=cv2.INTER_NEAREST)
    camera = CameraParams(width=1280, height=720, hfov_deg=120, pitch_deg=-1.5)
    column = np.degrees(np.arctan((np.arange(1280) - 640) / (640 / math.tan(math.radians(60)))))
    meter = TurnMeter(camera)
    assert meter.turned() is None                       # no picture yet
    for heading in (90.0, 90.0 + step):
        frame = np.full((720, 1280), 128, np.uint8)
        frame[:370] = walls[:370][:, ((heading + column) * 10).astype(int) % 3600]
        meter.push(frame)
    assert meter.now.shape[1] == WIDTH
    assert meter.turned() == pytest.approx(step, abs=0.4)
    for _ in range(2):
        meter.push(np.full((720, 1280), 128, np.uint8))
    assert meter.turned() is None                       # nothing to see: no guess


@pytest.mark.parametrize("right", [True, False])
def test_slow_car_finishes_a_blind_u_turn(right):
    old = _drive(_u_turn_sim(SLOW, (60, 130), right), 18, blind_turn=None)
    assert old[2] and old[0].reason == "high_uncertainty"      # the old rule: stopped mid-turn
    ctl, info, stopped, most = _drive(_u_turn_sim(SLOW, (60, 130), right), 18)
    assert not stopped and info["off_track_events"] == 0 and info["progress"] > 0.5
    assert 40 < most < 120


def test_normal_speed_u_turn_still_works():
    _, info, stopped, _ = _drive(_u_turn_sim(NORMAL, (60, 130)), 18)
    assert not stopped and info["off_track_events"] == 0 and info["laps"] >= 1


@pytest.mark.parametrize("speed", [NORMAL, SLOW])
def test_line_that_never_comes_back_stops_the_car(speed):
    s = _u_turn_sim(speed, (60, 180))
    seen, view = [], s.camera.render
    bare = np.full_like(s.track.image, MAT)

    def gone(image, x, y, heading, ppcm):               # from 60 deg on: never a line again
        seen.append(math.degrees(heading) > 60 or (bool(seen) and seen[-1]))
        return view(bare if seen[-1] else image, x, y, heading, ppcm)

    s.camera.render = gone
    ctl, _, stopped, most = _drive(s, 25)
    assert stopped and most < 150                        # 120 deg + rolling out


def test_without_a_view_of_the_room_it_stops_as_before():
    ctl, _, stopped, _ = _drive(_u_turn_sim(SLOW, (60, 130), room=False), 18)
    assert stopped and ctl.reason == "high_uncertainty"


def test_off_the_mat_stops_at_once_even_in_a_blind_turn():
    ctl = real_lane_follower(640, 360, 20)
    ctl.log_events = False
    ctl.max_speed, ctl.min_speed = 20, 16
    ctl.kf.update((0.0, 0.0, 0.0))
    ctl.wheel = ctl._wheel_s = 90.0
    ctl.turn_meter.turned = lambda: 2.0
    mat, floor = np.full((360, 640, 3), (180, 105, 255), np.uint8), np.full((360, 640, 3), 128, np.uint8)
    for _ in range(30):
        wheel, speed = ctl(mat)
    assert speed > 0 and wheel > 85                      # 1.5 s blind: still turning
    assert ctl(floor)[1] == 0 and ctl.reason == "off_track"
    assert ctl(mat)[1] == 0                              # and it does not start again blind
