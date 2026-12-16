"""Checks for the real-car link, using the fake car. Run: python -m pytest -q"""
import time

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
