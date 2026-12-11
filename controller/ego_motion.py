"""Ego-motion from FPV video: how fast is the car moving? (visual odometry on the ground)

Every frame:
  1. Find trackable points on the ground in front of the car (dash corners, line edges,
     paper/floor texture) - only where the ground is 8-40 cm away, so depth is reliable.
  2. Track them into the next frame (pyramidal Lucas-Kanade optical flow).
  3. Map both positions onto the ground plane in cm (inverse camera homography).
  4. Fit the rigid ground motion between the frames (RANSAC, so moving feet and bad
     tracks are ignored). The car moved forward by as much as the ground moved backward.
     A car can only turn while rolling, so the turn rate also gives a minimum speed.
  5. Median of the last 5 measurements (one bad frame cannot spoil it), then smoothed
     -> forward speed (cm/s) and turn rate (deg/s).
  6. Convert to what the car is doing, with the car model (inverse of sim.car):
       Speed % from the speed (dead-band + max speed),
       Wheel % from the steering angle that gives this turn at this speed
       (bicycle model: turn rate = speed * tan(steer) / wheelbase).

The absolute scale depends on the camera calibration (camera height); the speed %
additionally on the car's max speed, the wheel % on its wheelbase and steering lock. Both are in CameraParams / CarParams.
"""
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from sim.camera import CameraParams, FPVCamera
from sim.car import CarParams


QUALITY = 0.05    # only clear corners (dash corners, line edges); plain paper has none
MIN_EIG = 1e-3    # drop points without enough texture to be tracked reliably


class EgoMotion:
    def __init__(self, camera=None, fps=30, car=None, near_cm=8.0, far_cm=40.0,
                 half_span_cm=35.0, max_points=250, smooth=0.25):
        cam = replace(camera or CameraParams(), noise_std=0, blur=0)
        self.fps, self.car, self.smooth = fps, car or CarParams(), smooth
        H = FPVCamera(cam).homography(0.0, 0.0, 0.0, 1.0)          # ground cm -> pixel
        self.H_inv = np.linalg.inv(H)                               # pixel -> ground cm
        # Image mask: pixels whose ground point is near enough to measure motion well.
        u, v = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
        g = np.stack([u.ravel(), v.ravel(), np.ones(u.size)]) .T @ self.H_inv.T
        w = g[:, 2]
        fwd, right = g[:, 0] / w, g[:, 1] / w
        ok = (w > 0) & (fwd > near_cm) & (fwd < far_cm) & (np.abs(right) < half_span_cm)
        self.mask = (ok.reshape(cam.height, cam.width) * 255).astype(np.uint8)
        self.max_points = max_points
        self.reset()

    def reset(self):
        self.prev = None
        self.raw = deque(maxlen=5)       # last raw per-frame speeds
        self.raw_yaw = deque(maxlen=5)   # last raw per-frame turn rates
        self.speed_cms = 0.0             # smoothed forward speed
        self.yaw_rate = 0.0              # smoothed turn rate, deg/s, + = turning right
        self.wheel = 50.0                # last measured Wheel %
        self.n_tracked = 0

    def _to_ground(self, pts):
        g = np.column_stack([pts, np.ones(len(pts))]) @ self.H_inv.T
        return g[:, :2] / g[:, 2:3]

    def update(self, frame):
        """Feed the next frame; returns the smoothed forward speed in cm/s."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        prev, self.prev = self.prev, gray
        if prev is None:
            return self.speed_cms
        p0 = cv2.goodFeaturesToTrack(prev, self.max_points, QUALITY, 5, mask=self.mask)
        v_now = yaw_now = None
        if p0 is not None and len(p0) >= 8:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, winSize=(21, 21), maxLevel=3,
                                             minEigThreshold=MIN_EIG)
            good = st.ravel() == 1
            if good.sum() >= 8:
                g0 = self._to_ground(p0[good].reshape(-1, 2))
                g1 = self._to_ground(p1[good].reshape(-1, 2))
                M, inl = cv2.estimateAffinePartial2D(g0, g1, method=cv2.RANSAC,
                                                     ransacReprojThreshold=0.5)
                if M is not None and inl is not None and inl.sum() >= 6:
                    self.n_tracked = int(inl.sum())
                    # Ground points move backward (and rotate) as the car drives forward.
                    angle = np.arctan2(M[1, 0], M[0, 0])
                    yaw_now = float(-np.degrees(angle) * self.fps)
                    v_now = max(0.0, float(-M[0, 2]) * self.fps)   # no reverse
                    # A car can only turn while rolling: turning at this rate needs at
                    # least this speed (full steering lock). Catches turns where a rough
                    # camera calibration leaks the rotation into the forward motion.
                    v_turn = abs(np.radians(yaw_now)) * self.car.wheelbase_cm / \
                        np.tan(np.radians(self.car.max_steer_deg))
                    v_now = max(v_now, v_turn)
        if v_now is not None:                          # nothing to track: keep the estimate
            self.raw.append(v_now)
            self.raw_yaw.append(yaw_now)
        if self.raw:
            self.speed_cms += self.smooth * (float(np.median(self.raw)) - self.speed_cms)
            self.yaw_rate += self.smooth * (float(np.median(self.raw_yaw)) - self.yaw_rate)
        return self.speed_cms

    def wheel_percent(self):
        """Measured steering as a Wheel % (0 = full left, 50 = straight, 100 = full right).

        A car that stands still shows no turning, so its steering cannot be seen; at a
        crawl the turn is too small to measure. Then the last value is kept."""
        p = self.car
        if self.speed_cms >= 3.0:
            steer = np.degrees(np.arctan(np.radians(self.yaw_rate) * p.wheelbase_cm / self.speed_cms))
            self.wheel = float(np.clip(50 + 50 * (steer - p.steer_trim_deg) / p.max_steer_deg, 0, 100))
        return self.wheel

    def speed_percent(self):
        """Smoothed speed as a Speed % command (inverse of the car model)."""
        p = self.car
        if self.speed_cms < 1.0:
            return 0.0
        pct = p.speed_deadband + (100 - p.speed_deadband) * self.speed_cms / p.max_speed_cms
        return float(np.clip(pct, 0, 100))
