"""How far the car has really turned, measured from the room above the floor.

Far things (walls, doors, lamps) shift sideways in the picture when the car turns, and
hardly at all when it drives on. So their shift gives the turn itself, whatever the car's
speed: with a weak battery the same command turns the car only half as fast.
"""
import math

import cv2
import numpy as np

WIDTH = 320           # pictures are measured at this width: 3 ms a frame, ~4 % error
MIN_POINTS = 8        # fewer tracked points: no measurement


class TurnMeter:
    def __init__(self, camera):
        """camera: sim.camera.CameraParams of the FPV camera (size, field of view, tilt)."""
        self.size = (WIDTH, int(round(WIDTH * camera.height / camera.width)))
        self.f = WIDTH / 2 / math.tan(math.radians(camera.hfov_deg) / 2)
        horizon = self.size[1] / 2 - self.f * math.tan(math.radians(camera.pitch_deg))
        # Above the horizon, without the corners (on-screen text, lens distortion).
        self.rows = (8, int(np.clip(horizon - 12, 0, self.size[1])))
        self.reset()

    def reset(self):
        self.prev = self.now = None
        self._turned = ()               # the last measurement, () = not measured yet

    def push(self, frame):
        """The next picture (every frame)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        self.prev, self.now = self.now, cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA)
        self._turned = ()

    def turned(self):
        """Degrees turned between the last two pictures (+ = right), None if not measurable."""
        if self._turned == ():
            self._turned = (self._measure(),)           # once per picture, for all who ask
        return self._turned[0]

    def _measure(self):
        top, bottom = self.rows
        if self.prev is None or bottom - top < 40:
            return None
        mask = np.zeros_like(self.prev)
        mask[top:bottom, WIDTH // 12:-(WIDTH // 12)] = 255
        p = cv2.goodFeaturesToTrack(self.prev, 120, 0.01, 8, mask=mask)
        if p is None or len(p) < MIN_POINTS:
            return None
        lk = dict(winSize=(31, 31), maxLevel=4)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, self.now, p, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(self.now, self.prev, q, None, **lk)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - p).reshape(-1, 2).max(1) < 1)
        if good.sum() < MIN_POINTS:
            return None
        a, b = (np.degrees(np.arctan((z.reshape(-1, 2)[good, 0] - WIDTH / 2) / self.f)) for z in (p, q))
        return float(-np.median(b - a))              # the median ignores people walking by
