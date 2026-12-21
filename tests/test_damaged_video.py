"""Race 2026-12-21 14:46: a lost video frame smeared the next pictures (H.264 builds each
frame on the last); the follower read block edges as dashes and straightened the car in a
turn, then held that wheel when the line was lost. Three defences are checked here."""
import math

import av
import numpy as np
from fractions import Fraction

from car import protocol as P
from run_car import real_lane_follower

FPS = 20


# --------------------------------------------------------- 1. receiver: damage gate
def test_keyframe_detection():
    assert P.is_keyframe(b"\0\0\0\1\x67abc\0\0\1\x68x\0\0\1\x65slice")   # H.264 SPS, PPS, IDR
    assert P.is_keyframe(b"\0\0\1\x65slice")                             # H.264 IDR alone
    assert not P.is_keyframe(b"\0\0\0\1\x41slice")                        # H.264 P slice
    assert P.is_keyframe(b"\0\0\0\1\x40\x01vps", "hevc")                  # H.265 VPS
    assert P.is_keyframe(b"\0\0\1\x26\x01idr", "hevc")                    # H.265 IDR_W_RADL
    assert not P.is_keyframe(b"\0\0\1\x02\x01trail", "hevc")              # H.265 TRAIL_R
    assert not P.is_keyframe(b"junk")


def test_gate_holds_pictures_from_a_lost_frame_to_the_next_keyframe():
    g = P.DamageGate(max_wait_s=1.2)
    t = 0.0
    assert g.frame(0, 0, True, t) and g.frame(1, 0, False, t) and g.frame(2, 0, False, t)
    assert not g.frame(4, 0, False, t)                  # frame 3 never arrived
    assert not g.frame(5, 0, False, t + 0.1) and g.damaged
    assert g.frame(6, 0, True, t + 0.2) and not g.damaged   # keyframe: clean again
    assert not g.frame(7, 1, False, t + 0.3)            # a frame came incomplete (dropped)
    assert g.frame(8, 1, True, t + 0.4)
    g.damage(t + 0.5)                                   # the decoder failed
    assert not g.frame(9, 1, False, t + 0.5)
    assert g.frame(10, 1, False, t + 1.8)               # no keyframe for 1.2 s: let through
    assert [g.picture(ok) for ok in (True, False, False)] == [True, False, False] and g.held == 2


def test_gate_with_a_real_h264_stream():
    """Encode like the car (a keyframe a second), lose one frame: the gate holds back
    exactly the pictures up to the next keyframe."""
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height, enc.pix_fmt = 160, 96, "yuv420p"
    enc.time_base, enc.framerate = Fraction(1, 25), Fraction(25)
    enc.gop_size = 25
    enc.options = {"preset": "ultrafast", "tune": "zerolatency"}
    packets = []
    for k in range(60):
        img = np.full((96, 160, 3), (k * 4) % 255, np.uint8)
        pic = av.VideoFrame.from_ndarray(img, format="bgr24")
        pic.pts = k
        packets += [bytes(p) for p in enc.encode(pic)]
    keys = [i for i, p in enumerate(packets) if P.is_keyframe(p)]
    assert keys[:3] == [0, 25, 50]
    dec, gate, shown = av.CodecContext.create("h264", "r"), P.DamageGate(), []
    for no, p in enumerate(packets):
        if no == 10:                                    # lost on the Wi-Fi
            continue
        show = gate.frame(no, 0, P.is_keyframe(p), no / 25)
        for _ in dec.decode(av.Packet(p)):
            if gate.picture(show):
                shown.append(no)
    assert 9 in shown and not any(11 <= n < 25 for n in shown) and 25 in shown
    assert gate.held == 14


# --------------------------------------------------- 2. follower: hardest recent turn
def _ctl():
    ctl = real_lane_follower(640, 360, FPS)
    ctl.dt = 1 / FPS
    ctl.max_speed, ctl.min_speed = 20, 16
    return ctl


def _line(angle_deg):
    r = np.arange(12.0, 46.0, 5.5)
    a = math.radians(angle_deg)
    return np.column_stack([r * math.cos(a), r * math.sin(a)])


def _follow(ctl, angle):
    ctl.path = _line(angle)
    return ctl._follow()


def test_line_lost_after_a_misread_keeps_the_hardest_recent_turn():
    ctl = _ctl()
    ctl.p_max = None                                    # the hold before step 3 (Kalman)
    blank = np.full((360, 640, 3), 128, np.uint8)
    for _ in range(10):
        _follow(ctl, -30)                               # turning left
    hard = ctl.wheel
    for a in (-22, -14, -8):                            # misread pulls the target straight
        _follow(ctl, a)
    assert ctl.wheel > hard + 10
    wheels = [ctl(blank)[0] for _ in range(int(0.7 * FPS))]
    assert wheels[0] == wheels[1] or abs(wheels[1] - wheels[0]) <= 300 / FPS + 1e-9
    assert abs(wheels[-1] - hard) < 1e-6                # back to the turn it was making


def test_one_missed_frame_does_not_move_the_wheel():
    ctl = _ctl()
    blank = np.full((360, 640, 3), 128, np.uint8)
    for _ in range(10):
        _follow(ctl, -30)
    for a in (-22, -14, -8):
        _follow(ctl, a)
    w = ctl.wheel
    assert ctl(blank)[0] == w                           # 0.05 s lost: hold as it was


def test_nearly_straight_or_off_keeps_the_last_wheel():
    ctl = _ctl()
    blank = np.full((360, 640, 3), 128, np.uint8)
    for _ in range(10):
        _follow(ctl, 1)
    w = ctl.wheel
    assert all(ctl(blank)[0] == w for _ in range(10))
    ctl = _ctl()
    ctl.hold_peak = None                                # the simulator default
    for _ in range(10):
        _follow(ctl, -30)
    for a in (-22, -14, -8):
        _follow(ctl, a)
    w = ctl.wheel
    assert all(ctl(blank)[0] == w for _ in range(10))


# ------------------------------------------- 3. follower: chains back toward the car
def test_chain_coming_back_toward_the_car_is_not_followed():
    ctl = _ctl()
    ctl.find_dashes = lambda frame: np.array([[24.0, -7.0], [19.0, -11.0], [18.0, -17.0], [25.0, -20.0]])
    assert not ctl.detect(None)                         # 25 -> 22 cm: block edges, not a line
    ctl.find_dashes = lambda frame: np.array([[15.0, -2.0], [20.0, -5.0], [24.0, -10.0], [27.0, -16.0]])
    assert ctl.detect(None)                             # 15 -> 31 cm: a curving line
    ctl.fan_back = None
    ctl.find_dashes = lambda frame: np.array([[24.0, -7.0], [19.0, -11.0], [18.0, -17.0], [25.0, -20.0]])
    assert ctl.detect(None)
