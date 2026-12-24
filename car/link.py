"""Live connection to the real car: finds it, receives the camera, sends Wheel / Speed.

    link = CarLink().start()          # may be started before the Wi-Fi is connected
    frame, number = link.latest()     # newest BGR frame (None until the camera is on)
    link.drive(wheel, speed)          # call it again at least every COMMAND_TIMEOUT seconds
    link.close()                      # stops the car
"""
import socket
import threading
import time
from collections import deque

import av
from av.codec.context import Flags

from . import protocol as P

DRIVE_PERIOD = 0.05         # s between drive packets (same as the phone app)
COMMAND_TIMEOUT = 0.3       # s without a new drive() call -> the car is stopped
LINK_TIMEOUT = 8.0          # s without any answer -> the car is gone
VIDEO_TIMEOUT = 1.5         # s without a frame -> the video is lost
RTSP_DELAY = 4.0            # s to wait for UDP video before trying RTSP


class CarLink:
    def __init__(self, ip=P.CAR_IP, hello_port=P.HELLO_PORT, drive_port=P.DRIVE_PORT,
                 video_port=P.VIDEO_PORT, rtsp=True):
        self.ip, self.hello_port, self.drive_port, self.video_port = ip, hello_port, drive_port, video_port
        self.rtsp = rtsp
        self.codec = self.source = self.error = None
        self.packets = 0                        # UDP video packets received
        self.assembler = P.FrameAssembler()
        self.gate = P.DamageGate()              # no smeared pictures after a lost frame
        self._frame, self._frame_no = None, 0
        self._times = deque(maxlen=30)          # arrival times of the last frames
        self._last_reply = self._last_frame = float("-inf")
        self._command, self._command_time, self._trim = (50.0, 0.0), float("-inf"), 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = []

    # ------------------------------------------------------------------ public
    def start(self):
        jobs = [self._hello_loop, self._drive_loop, self._udp_video_loop]
        if self.rtsp:
            jobs.append(self._rtsp_loop)
        self._threads = [threading.Thread(target=j, daemon=True) for j in jobs]
        for t in self._threads:
            t.start()
        return self

    def drive(self, wheel, speed, trim=0):
        """wheel 0..100 (50 = straight), speed -100..100 (negative = reverse)."""
        with self._lock:
            self._command, self._trim, self._command_time = (wheel, speed), trim, time.monotonic()

    def latest(self):
        with self._lock:
            return self._frame, self._frame_no

    @property
    def has_video(self):
        return time.monotonic() - self._last_frame < VIDEO_TIMEOUT

    @property
    def connected(self):
        return self.has_video or time.monotonic() - self._last_reply < LINK_TIMEOUT

    @property
    def fps(self):
        t = list(self._times)
        return (len(t) - 1) / (t[-1] - t[0]) if self.has_video and len(t) > 1 and t[-1] > t[0] else 0.0

    def on_car_network(self):
        """True if this computer has an address in the car's network. Sends nothing."""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.connect((self.ip, self.hello_port))
                return s.getsockname()[0].rsplit(".", 1)[0] == self.ip.rsplit(".", 1)[0]
            except OSError:
                return False

    def status(self):
        if self.error:
            return self.error
        if self.has_video:
            held = f"  {self.gate.held} damaged held back" if self.gate.held else ""
            return f"CONNECTED  {self.source} {self.codec}  {self.fps:.0f} fps{held}"
        if self.connected:
            return "Car found, waiting for video (see README 4.7 if this stays)"
        if self.on_car_network():
            return "On the car's network, calling the car..."
        return "Searching: connect this computer's Wi-Fi to WL_FPV_CAR_..."

    def close(self):
        """Stop the car, then disconnect."""
        was_connected = self.connected
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
        if was_connected:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                try:
                    for _ in range(5):          # UDP can get lost, so say "stop" a few times
                        s.sendto(P.drive_packet(), (self.ip, self.drive_port))
                        time.sleep(0.02)
                    s.sendto(P.HELLO, (self.ip, self.hello_port))
                except OSError:
                    pass

    # ----------------------------------------------------------------- threads
    def _hello_loop(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind(("", P.HELLO_PORT))          # the phone app also sends from this port
        except OSError:
            pass                                # busy: any other port
        s.settimeout(0.25)
        next_hello = 0.0
        with s:
            while not self._stop.is_set():
                try:
                    if time.monotonic() >= next_hello:
                        next_hello = time.monotonic() + (3.0 if self.has_video else 1.0)
                        s.sendto(P.HELLO, (self.ip, self.hello_port))
                        s.sendto(P.START_VIDEO, (self.ip, self.hello_port))
                    data, addr = s.recvfrom(256)
                    if addr[0] == self.ip and data.startswith(P.REPLY_MAGIC):
                        self._last_reply = time.monotonic()
                except TimeoutError:
                    pass
                except OSError:                 # no network yet
                    self._stop.wait(0.25)

    def _drive_loop(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            while not self._stop.wait(DRIVE_PERIOD):
                if not self.connected:
                    continue
                with self._lock:
                    fresh = time.monotonic() - self._command_time < COMMAND_TIMEOUT
                    (wheel, speed), trim = self._command if fresh else (50.0, 0.0), self._trim
                try:
                    s.sendto(P.drive_packet(wheel, speed, trim), (self.ip, self.drive_port))
                except OSError:
                    pass

    def _publish(self, picture, source):
        image = picture.to_ndarray(format="bgr24")
        now = time.monotonic()
        with self._lock:
            self._frame, self._frame_no = image, self._frame_no + 1
        self._times.append(now)
        self._last_frame, self.source = now, source

    def _udp_video_loop(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        s.settimeout(0.5)
        while not self._stop.is_set():
            try:
                s.bind(("", self.video_port))
                self.error = None
                break
            except OSError:
                self.error = f"UDP port {self.video_port} is busy: close the other program that shows the car's video"
                self._stop.wait(1.0)
        decoder, codec = None, None
        with s:
            while not self._stop.is_set():
                try:
                    data, addr = s.recvfrom(65535)
                except OSError:                 # timeout or no network
                    continue
                if addr[0] != self.ip:
                    continue
                self.packets += 1
                frame = self.assembler.feed(data)
                if frame is None:
                    continue
                now = time.monotonic()
                show = self.gate.frame(self.assembler.frame_no, self.assembler.dropped,
                                       P.is_keyframe(frame, codec or "h264"), now)
                found = P.detect_codec(frame)
                if found and found != codec:    # first keyframe: now we know how to decode
                    codec = self.codec = found
                    decoder = av.CodecContext.create(codec, "r")
                    decoder.thread_count = 1    # more threads would delay the picture
                    decoder.flags |= Flags.low_delay
                if decoder is None:
                    continue
                try:
                    for picture in decoder.decode(av.Packet(frame)):   # always decode: the
                        if self.gate.picture(show):                     # next frames need it
                            self._publish(picture, "UDP")
                except av.FFmpegError:
                    self.gate.damage(now)       # damaged frame, the next keyframe repairs it

    def _rtsp_loop(self):
        """Older cars (6401): only used when no UDP video arrives."""
        waiting_since = None
        transports = ["tcp", "udp"]
        while not self._stop.wait(0.5):
            if self.has_video or not self.on_car_network():
                waiting_since = None
                continue
            waiting_since = waiting_since or time.monotonic()
            if time.monotonic() - waiting_since < RTSP_DELAY:
                continue
            try:
                socket.create_connection((self.ip, P.RTSP_PORT), timeout=1.0).close()
                options = {"rtsp_transport": transports[0], "fflags": "nobuffer", "flags": "low_delay",
                           "analyzeduration": "500000"}
                with av.open(f"rtsp://{self.ip}{P.RTSP_PATH}", options=options, timeout=(5.0, 2.0)) as stream:
                    video = stream.streams.video[0]
                    video.codec_context.thread_count = 1
                    for picture in stream.decode(video):
                        self.codec = video.codec_context.name
                        self._publish(picture, "RTSP")
                        if self._stop.is_set():
                            return
            except (OSError, av.FFmpegError, IndexError):
                transports.reverse()            # try the other transport next time
