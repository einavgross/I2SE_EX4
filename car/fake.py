"""A pretend car on this computer, to test the controller without the real one.

It speaks the same Wi-Fi protocol (hello, drive packets, H.264 video over UDP).
Behind it is the simulator, so driving commands really move the picture.
"""
import socket
import threading
import time
from fractions import Fraction

import av
import cv2

from sim import RCSim

from . import protocol as P

IP = "127.0.0.1"
COMMAND_TIMEOUT = 0.5


class FakeCar:
    def __init__(self, hello_port=33459, drive_port=33458, video_port=P.VIDEO_PORT, fps=25):
        self.ports = dict(hello_port=hello_port, drive_port=drive_port, video_port=video_port)
        self.fps = fps
        self.sim = RCSim("default", fps=fps)
        self.command = (50.0, 0.0, 0)       # last valid (wheel, speed, trim)
        self.bad_packets = 0
        self._command_time = 0.0
        self._viewer = None                 # IP that asked for video
        self._stop = threading.Event()
        self._threads = []

    def start(self):
        self._hello = self._bind(self.ports["hello_port"])
        self._drive = self._bind(self.ports["drive_port"])
        self._threads = [threading.Thread(target=f, daemon=True)
                         for f in (self._hello_loop, self._drive_loop, self._video_loop)]
        for t in self._threads:
            t.start()
        return self

    def close(self):
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._hello.close()
        self._drive.close()

    @staticmethod
    def _bind(port):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind((IP, port))
        s.settimeout(0.2)
        return s

    def _hello_loop(self):
        while not self._stop.is_set():
            try:
                data, addr = self._hello.recvfrom(256)
                if data in (P.HELLO, P.START_VIDEO):
                    self._hello.sendto(data[:4] + bytes.fromhex("020000000100"), addr)
                if data == P.START_VIDEO:
                    self._viewer = addr[0]
            except OSError:
                pass

    def _drive_loop(self):
        while not self._stop.is_set():
            try:
                command = P.parse_drive(self._drive.recvfrom(256)[0])
            except OSError:
                continue
            if command:
                self.command, self._command_time = command, time.monotonic()
            else:
                self.bad_packets += 1

    def _video_loop(self):
        encoder = av.CodecContext.create("libx264", "w")
        encoder.width, encoder.height, encoder.pix_fmt = 640, 480, "yuv420p"
        encoder.time_base, encoder.framerate = Fraction(1, self.fps), Fraction(self.fps)
        encoder.gop_size = self.fps         # a keyframe every second, like the car
        encoder.options = {"preset": "ultrafast", "tune": "zerolatency"}
        number, next_time = 0, time.monotonic()
        self.sim.reset()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            while not self._stop.wait(max(0.0, next_time - time.monotonic())):
                next_time = max(next_time + 1 / self.fps, time.monotonic() - 0.2)
                wheel, speed, _ = self.command
                if time.monotonic() - self._command_time > COMMAND_TIMEOUT:
                    speed = 0.0
                frame, _ = self.sim.step(wheel, max(0.0, speed))    # the simulator has no reverse
                picture = av.VideoFrame.from_ndarray(cv2.resize(frame, (640, 480)), format="bgr24")
                picture.pts = number
                for packet in encoder.encode(picture):
                    for piece in P.split_frame(bytes(packet), number):
                        if self._viewer:
                            s.sendto(piece, (self._viewer, self.ports["video_port"]))
                number += 1
