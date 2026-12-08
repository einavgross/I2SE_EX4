"""Low-angle FPV camera: renders the top-down map into a front view with one homography.

The mat is a plane, so a pinhole camera sees it through a single 3x3 homography
H = K [r1 r2 t]. Everything above the horizon is filled with a simple "room" backdrop.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CameraParams:
    width: int = 320
    height: int = 240
    hfov_deg: float = 100.0      # wide-angle FPV lens
    height_cm: float = 8.0       # lens height above the mat
    pitch_deg: float = 20.0      # tilt down from horizontal
    forward_cm: float = 6.0      # lens position ahead of the rear axle
    blur: int = 3                # odd kernel size, 0 = off (real FPV video is soft)
    noise_std: float = 2.0       # sensor noise, 0 = off


class FPVCamera:
    def __init__(self, params=None, floor_color=(70, 75, 80), seed=0):
        self.p = p = params or CameraParams()
        self.floor_color = tuple(int(v) for v in floor_color)
        f = (p.width / 2) / np.tan(np.radians(p.hfov_deg) / 2)
        self.K = np.array([[f, 0, p.width / 2], [0, f, p.height / 2], [0, 0, 1]])
        a = np.radians(p.pitch_deg)
        self._ca, self._sa = np.cos(a), np.sin(a)
        # Horizon row (roll = 0, so it is a horizontal line). Mask a few rows below it
        # too: ground there is extremely far away and only aliases.
        self.horizon = int(np.clip(p.height / 2 - f * np.tan(a), 0, p.height))
        self.sky_rows = min(p.height, self.horizon + 2)
        self.backdrop = self._make_backdrop()
        # Pre-generated noise frames (drawing fresh noise each frame costs ~15 ms).
        rng = np.random.default_rng(seed)
        self._noise = [rng.normal(0, p.noise_std, (p.height, p.width, 3)).astype(np.int16)
                       for _ in range(8)] if p.noise_std > 0 else []
        self._noise_i = 0

    def _make_backdrop(self):
        p = self.p
        rows = max(self.sky_rows, 1)
        g = np.linspace(185, 120, rows)[:, None, None]       # wall: light at top, darker down
        wall = np.repeat(g, p.width, axis=1).repeat(3, axis=2)
        wall = wall * np.array([1.0, 0.98, 0.93])           # slightly warm indoor tint
        return wall.astype(np.uint8)

    def homography(self, x, y, heading, px_per_cm):
        """3x3 homography: top-down map pixels -> FPV image pixels."""
        p = self.p
        c, s = np.cos(heading), np.sin(heading)
        fwd = np.array([c, s, 0.0])
        right = np.array([-s, c, 0.0])
        down = np.array([0.0, 0.0, 1.0])      # world z points into the mat
        z_cam = self._ca * fwd + self._sa * down
        y_cam = self._ca * down - self._sa * fwd
        R = np.stack([right, y_cam, z_cam])   # world -> camera
        C = np.array([x + p.forward_cm * c, y + p.forward_cm * s, -p.height_cm])
        t = -R @ C
        H_world = self.K @ np.column_stack([R[:, 0], R[:, 1], t])
        return H_world @ np.diag([1 / px_per_cm, 1 / px_per_cm, 1.0])

    def render(self, track_image, x, y, heading, px_per_cm):
        """BGR uint8 FPV frame for the camera on a car at (x, y, heading)."""
        p = self.p
        H = self.homography(x, y, heading, px_per_cm)
        frame = cv2.warpPerspective(track_image, H, (p.width, p.height),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=self.floor_color)
        frame[:self.sky_rows] = self.backdrop
        if p.blur and p.blur > 1:
            frame = cv2.GaussianBlur(frame, (p.blur, p.blur), 0)
        if self._noise:
            self._noise_i = (self._noise_i + 1) % len(self._noise)
            frame = cv2.add(frame, self._noise[self._noise_i], dtype=cv2.CV_8U)
        return frame
