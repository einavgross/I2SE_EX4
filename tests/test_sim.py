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


def test_guide_view_differs_but_frame_stays_clean(sim):
    frame = sim.reset()
    guided = sim.view(guide=True)
    assert guided.shape == frame.shape
    # The guide (dashed middle line) is drawn only in the display view, so the view has
    # dark pixels near the image center that the clean controller frame does not have.
    h, w = frame.shape[:2]
    mid = lambda im: (im[h // 2:, w // 2 - 20:w // 2 + 20].mean(axis=2) < 80).sum()
    assert mid(guided) > 50 and mid(frame) == 0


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


def test_baseline_controller_completes_a_lap_under_a_minute(sim):
    ctl = LaneFollower()
    frame = sim.reset()
    for _ in range(60 * sim.fps):
        frame, info = sim.step(*ctl(frame))
        if info["laps"] >= 1:
            break
    assert info["laps"] >= 1 and info["off_track_events"] == 0
