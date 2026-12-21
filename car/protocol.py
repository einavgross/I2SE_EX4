"""Wi-Fi protocol of the WLtoys 1:64 FPV cars (6401 / 6405, hotspot WL_FPV_CAR_xxxxxxxx).

The protocol was decoded by the community from packet captures:
  https://github.com/alexschultze/RC-Controller-wifi.app
  https://github.com/lcgamboa/WL-Tech-FPV-CAR-6405
  https://github.com/SnoopGER/wltoys-fpv-cockpit

  UDP 23459  hello: starts the camera, the car answers with a short packet
  UDP 23458  drive: 16 bytes, repeated every 50 ms
  UDP 1234   video, car -> computer (6405): frames cut into pieces with a 32-byte header
  RTSP       video of the older 6401: rtsp://172.16.11.1/live/ch00_1
"""
import struct

CAR_IP = "172.16.11.1"
HELLO_PORT, DRIVE_PORT, VIDEO_PORT, RTSP_PORT = 23459, 23458, 1234, 554
RTSP_PATH = "/live/ch00_1"
VIDEO_FPS = 25                  # the camera's frame rate (both models)

HELLO = bytes.fromhex("a88a210006000000010000000000")             # also sent alone when leaving
START_VIDEO = bytes.fromhex("a88a200008000000010002000000d204")   # d204 = port 1234
REPLY_MAGIC = b"\xa8\x8a"

DRIVE_HEAD = bytes.fromhex("ca47d5000000000066")
DRIVE_TAIL = 0x99

VIDEO_HEADER = struct.Struct("<4sIIIIHHII")  # magic, size, frame, -, -, pieces, index, offset, length
VIDEO_MAGIC = bytes.fromhex("c66ca55a")
MAX_FRAME = 4 << 20


def _byte(value):
    return max(1, min(255, 128 + round(value)))


def drive_packet(wheel=50.0, speed=0.0, trim=0):
    """wheel 0..100 (50 = straight, 0 = left), speed -100..100 (negative = reverse)."""
    steer, throttle, trim = _byte((wheel - 50) / 50 * 127), _byte(speed / 100 * 127), _byte(trim)
    return DRIVE_HEAD + bytes([steer, throttle, trim, 0, 0, steer ^ throttle ^ trim, DRIVE_TAIL])


def parse_drive(data):
    """Inverse of drive_packet: (wheel, speed, trim), or None if the packet is not valid."""
    if len(data) != 16 or not data.startswith(DRIVE_HEAD) or data[15] != DRIVE_TAIL:
        return None
    steer, throttle, trim, b, c, check = data[9:15]
    if steer ^ throttle ^ trim ^ b ^ c != check:
        return None
    return 50 + (steer - 128) / 127 * 50, (throttle - 128) / 127 * 100, trim - 128


class FrameAssembler:
    """Joins the video pieces back into whole compressed frames."""

    def __init__(self):
        self.frame_no, self.buf, self.seen, self.done = None, bytearray(), set(), False
        self.dropped = 0

    def feed(self, data):
        """Add one UDP packet. Returns the frame's bytes when it is complete, else None."""
        if len(data) < VIDEO_HEADER.size:
            return None
        magic, size, frame_no, _, _, pieces, index, offset, length = VIDEO_HEADER.unpack_from(data)
        piece = data[VIDEO_HEADER.size:VIDEO_HEADER.size + length]
        if (magic != VIDEO_MAGIC or not 0 < size <= MAX_FRAME or len(piece) != length
                or offset + length > size or index >= pieces):
            return None
        if frame_no != self.frame_no or size != len(self.buf):
            if self.frame_no is not None:
                if 0 < self.frame_no - frame_no < 5:
                    return None                     # late piece of an older frame
                self.dropped += not self.done
            self.frame_no, self.buf, self.seen, self.done = frame_no, bytearray(size), set(), False
        if self.done or index in self.seen:
            return None
        self.buf[offset:offset + length] = piece
        self.seen.add(index)
        self.done = len(self.seen) == pieces
        return bytes(self.buf) if self.done else None


def is_keyframe(frame, codec="h264"):
    """True if the compressed frame can be decoded on its own (H.264 SPS / IDR,
    H.265 VPS / SPS / IDR): it repairs the picture after a lost frame."""
    i = frame.find(b"\x00\x00\x01")
    while 0 <= i < len(frame) - 3:
        nal = frame[i + 3]
        if codec == "hevc":
            if (nal >> 1) & 0x3F in (19, 20, 32, 33):           # H.265 IDR / VPS / SPS
                return True
        elif nal & 0x1F in (5, 7):                              # H.264 IDR slice / SPS
            return True
        i = frame.find(b"\x00\x00\x01", i + 3)
    return False


class DamageGate:
    """Holds back damaged pictures. Each H.264 frame is built on the ones before it, so
    after a lost frame (or a decoder error) every picture is smeared - shifted blocks,
    which the lane follower can take for dashes - until the next keyframe (one a second
    on the car). Those pictures are not shown to the controller, so the car keeps its
    last command. After `max_wait_s` without a keyframe they are let through anyway."""

    def __init__(self, max_wait_s=1.2):
        self.max_wait = max_wait_s
        self.last_no, self.dropped = None, 0
        self.since = None               # when the damage started; None = the picture is clean
        self.held = 0                   # pictures held back so far

    @property
    def damaged(self):
        return self.since is not None

    def damage(self, now):
        if self.since is None:
            self.since = now

    def frame(self, frame_no, dropped, key, now):
        """A whole compressed frame arrived. True if its pictures may be shown."""
        lost = (self.last_no is not None and frame_no != self.last_no + 1) or dropped > self.dropped
        self.last_no, self.dropped = frame_no, dropped
        if key:                         # decodable on its own: clean again
            self.since = None
            return True
        if lost:
            self.damage(now)
        if self.since is not None and now - self.since > self.max_wait:
            self.since = None           # no keyframe for too long: show what there is
        return self.since is None

    def picture(self, ok):
        """Count a decoded picture; True if it may be shown."""
        self.held += not ok
        return ok


def split_frame(frame, frame_no, piece_size=1440):
    """What the car does: cut a compressed frame into UDP packets (for the fake car)."""
    pieces = [frame[i:i + piece_size] for i in range(0, len(frame), piece_size)]
    return [VIDEO_HEADER.pack(VIDEO_MAGIC, len(frame), frame_no, 0, 0, len(pieces), i,
                              i * piece_size, len(p)) + p for i, p in enumerate(pieces)]


def detect_codec(frame):
    """'h264' / 'hevc' if the frame carries stream parameters (a keyframe), else None."""
    i = frame.find(b"\x00\x00\x01")
    while 0 <= i < len(frame) - 3:
        nal = frame[i + 3]
        if nal & 0x9F == 7:             # H.264 SPS
            return "h264"
        if nal in (0x40, 0x42):         # H.265 VPS / SPS
            return "hevc"
        i = frame.find(b"\x00\x00\x01", i + 3)
    return None
