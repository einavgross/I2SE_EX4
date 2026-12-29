"""Laps counted without a start line, and race videos that play at the real speed."""
import csv
import time

import cv2
import numpy as np
import pytest

import run_car
from car import protocol as P
from controller.lap_counter import LAP_DEG, LapCounter
from tests.test_blind_turn import _u_turn_sim

RNG = np.random.default_rng(3)
START, OTHER, ALIKE = (cv2.resize(RNG.integers(0, 255, (6, 16), np.uint8), (320, 180)) for _ in range(3))
HAND = 255 - START                                      # nothing like the start
ALIKE = cv2.addWeighted(START, 0.62, ALIKE, 0.38, 0)    # looks a lot like the start


def _drive(counter, parts, t=0.0, dt=0.05):
    """parts: (seconds, degrees turned, picture, speed). Returns (lap times seen, end time)."""
    laps = []
    for seconds, deg, picture, speed in parts:
        n = int(round(seconds / dt))
        for _ in range(n):
            t += dt
            if (at := counter.update(picture, deg / n, speed, dt, t)) is not None:
                laps.append(at)
    return laps, t


LAP = [(1.0, 0, START, 16), (4.0, 200, OTHER, 16), (0.5, 0, OTHER, 16), (4.0, 210, OTHER, 16)]


def test_counts_laps_when_the_start_is_seen_again():
    laps, _ = _drive(LapCounter(), LAP * 3 + [(1.0, 0, START, 16)])
    assert laps == pytest.approx([9.5, 19.0, 28.5], abs=0.3)


def test_the_other_way_round():
    left = [(s, -d, p, v) for s, d, p, v in LAP]
    assert len(_drive(LapCounter(), left * 2 + [(1.0, 0, START, 16)])[0]) == 2


def test_the_start_seen_without_a_full_turn_is_not_a_lap():
    """Same view half way round, or while turning back and forth."""
    back = [(1.0, 0, START, 16), (2.0, 150, OTHER, 16), (2.0, -150, OTHER, 16)] * 4
    assert _drive(LapCounter(), back)[0] == []


def test_a_place_that_looks_like_the_start_is_not_a_lap():
    """Race 2026-12-24 22:36: 9 s into each 14 s lap a look-alike place, turned as far."""
    c = LapCounter()
    lap = [(1.0, 0, START, 16), (3.0, 180, OTHER, 16), (3.0, 60, OTHER, 16), (1.0, 170, OTHER, 16),
           (0.4, 0, ALIKE, 16), (2.0, 60, OTHER, 16), (3.0, -60, OTHER, 16)]
    laps, _ = _drive(c, lap * 3 + [(1.0, 0, START, 16)])
    match = c._match(c._view(ALIKE))
    assert 0.65 < match < 0.90                           # it could be taken for the start
    assert laps == pytest.approx([13.4, 26.8, 40.2], abs=0.4)


def test_counted_by_turning_when_the_start_is_never_recognised():
    laps, _ = _drive(LapCounter(), [(1.0, 0, START, 16)] + [(8.0, LAP_DEG, OTHER, 16)] * 4)
    assert len(laps) == 3                                # the 4th is not sure yet


def test_standing_still_before_the_start_and_during_a_lap():
    laps, _ = _drive(LapCounter(), [(3.0, 0, OTHER, 0)] + LAP[:2] + [(5.0, 0, OTHER, 0)] + LAP[2:]
                     + [(1.0, 0, START, 16)])
    assert laps == pytest.approx([17.5], abs=0.3)        # the start is where it began to drive


def test_a_hand_in_front_of_the_camera_at_the_start():
    """Race 2026-12-27 17:18: the first picture was a hand, so the start was never seen again."""
    hand = [(0.2, 0, HAND, 16)]
    laps, _ = _drive(LapCounter(), hand + LAP * 2 + [(1.0, 0, START, 16)])
    assert laps == pytest.approx([9.7, 19.2], abs=0.4)


def test_turned_round_on_the_track_is_not_a_lap():
    """Race 2026-12-21 21:49: after lap 1 the car drove back the other way."""
    back = [(4.0, -200, OTHER, 16), (4.0, -210, OTHER, 16), (1.0, 0, START, 16)]
    assert len(_drive(LapCounter(), LAP + [(1.0, 0, START, 16)] + back)[0]) == 1


def test_carried_by_hand_is_not_a_lap():
    """Race 2026-12-21 21:13: the turning while the car was carried made a lap."""
    carried = [(2.0, 100, OTHER, 16), (3.0, 300, OTHER, 0), (4.0, 300, OTHER, 16)]
    assert len(_drive(LapCounter(), LAP + [(1.0, 0, START, 16)] + carried)[0]) == 1


def test_a_weak_match_waits_for_the_real_start():
    """Race 2026-12-21 21:49: a similar view 0.8 s before the start was taken for it."""
    before = [(1.0, 0, START, 16), (8.0, 400, OTHER, 16), (0.2, 0, ALIKE, 16), (0.6, 10, OTHER, 16)]
    laps, _ = _drive(LapCounter(), before + [(1.0, 0, START, 16)])
    assert laps == pytest.approx([9.85], abs=0.1)


def test_a_lap_done_just_before_the_race_ends():
    c = LapCounter()
    assert _drive(c, LAP + [(0.2, 0, START, 16)])[0] == []      # not confirmed yet
    assert c.finish() == pytest.approx(9.55, abs=0.1)
    assert c.finish() is None


def test_key_l_makes_this_place_the_start():
    c = LapCounter()
    _, t = _drive(c, LAP[:3])
    c.here(t)
    laps, _ = _drive(c, [(1.0, 0, ALIKE, 16), (4.0, 210, OTHER, 16), (4.0, 200, OTHER, 16), (1.0, 0, ALIKE, 16)], t)
    assert len(laps) == 1


def _pilot(monkeypatch, tmp_path):
    clock = [100.0]
    monkeypatch.setattr(run_car.time, "monotonic", lambda: clock[0])
    return run_car.Autopilot(run_car.real_lane_follower, tmp_path), clock


def test_race_counts_its_laps_and_the_video_plays_at_the_real_speed(monkeypatch, tmp_path):
    """The whole program on a simulated race at 19 frames/s (the video is written at 25)."""
    sim = _u_turn_sim(200, (999, 999))
    pilot, clock = _pilot(monkeypatch, tmp_path)
    frame, seconds = sim.reset(), 36
    pilot.start()
    for i in range(seconds * 19):
        clock[0] += 1 / 19
        wheel, speed = pilot.update(frame, i, auto=True, limit=20, manual=(50, 0))
        frame, info = sim.step(wheel, speed, dt=1 / 19)
    pilot.end_race()
    assert info["laps"] >= 2 and len(pilot.timer.laps) == info["laps"]
    race = next(tmp_path.iterdir())
    rows = list(csv.DictReader(open(race / "laps.csv")))
    # These walls are infinitely far: all of a straight looks like the start, so a lap may be
    # timed a straight early or late. In the real room things are near, and it is exact.
    assert [float(r["lap_time"]) for r in rows] == pytest.approx(info["lap_times"], abs=2.5)
    commands = list(csv.DictReader(open(race / "commands.csv")))
    for name in ("original.mp4", "overlay.mp4"):
        video = cv2.VideoCapture(str(race / name))
        frames, fps = video.get(cv2.CAP_PROP_FRAME_COUNT), video.get(cv2.CAP_PROP_FPS)
        assert frames == len(commands)                   # still one row per frame
        assert frames / fps == pytest.approx(seconds, abs=0.5)
        video.set(cv2.CAP_PROP_POS_FRAMES, frames - 2)
        assert video.read()[0]


def test_laps_are_counted_driving_by_hand(monkeypatch, tmp_path):
    from controller.turn_meter import TurnMeter
    pilot, clock = _pilot(monkeypatch, tmp_path)
    seen = []
    pilot.lap_counter.update = lambda pic, turned, speed, dt, now: seen.append((pic is not None, turned, speed))
    monkeypatch.setattr(TurnMeter, "_measure", lambda self: 1.5)
    pilot.timer.go(clock[0])
    for i in range(3):
        clock[0] += 0.05
        pilot.update(np.full((360, 640, 3), 120, np.uint8), i, auto=False, limit=20, manual=(50, 18))
    assert seen == [(True, 1.5, 18)] * 3


def test_a_file_that_is_no_video_is_left_alone(tmp_path):
    p = tmp_path / "x.mp4"
    p.write_bytes(b"not a video at all, just text")
    assert run_car.set_video_fps(p, 25, 19) is False
    assert p.read_bytes() == b"not a video at all, just text"
