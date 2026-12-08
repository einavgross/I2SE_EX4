"""Baseline vision controller: FPV frame -> (wheel %, speed %).

Uses only the camera image (no simulator ground truth), so the same code can run on
the real car's video. Deliberately simple; it is a starting point for the real
control-loop framework, not the final racer.

Method: scan a few image rows from the bottom up, find the dark (black line) pixels,
take the nearest line on each side of the previous center, and use the midpoint as the
lane center. Missing side -> estimate it from the remembered lane width of that row.
"""
import cv2
import numpy as np


class LaneFollower:
    def __init__(self, width=320, height=240, dark_thresh=55,
                 rows=(0.92, 0.85, 0.78, 0.71, 0.64, 0.57, 0.50, 0.44),
                 kp=1.2, kd=0.4, max_speed=70, min_speed=35):
        self.w, self.h = width, height
        self.dark = dark_thresh
        self.rows = [int(r * height) for r in rows]
        self.kp, self.kd = kp, kd
        self.max_speed, self.min_speed = max_speed, min_speed
        self.lane_px = {r: width * (0.9 - 0.6 * i / len(self.rows)) for i, r in enumerate(self.rows)}
        self.reset()

    def reset(self):
        self.prev_err = 0.0
        self.centers = []   # (x, y) lane-center points of the last frame, for the overlay
        self.wheel, self.speed = 50.0, 0.0

    # ------------------------------------------------------------------ perception
    def find_center(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ref = self.w / 2
        centers = []
        for r in self.rows:
            cols = np.flatnonzero(gray[r] < self.dark)
            left = cols[cols < ref]
            right = cols[cols > ref]
            L = left.max() if left.size else None
            R = right.min() if right.size else None
            width = self.lane_px[r]
            if L is not None and R is not None:
                if R - L > 0.25 * width:          # plausible lane
                    self.lane_px[r] = 0.8 * width + 0.2 * (R - L)
                    c = (L + R) / 2
                else:
                    c = ref
            elif L is not None:
                c = L + width / 2
            elif R is not None:
                c = R - width / 2
            else:
                continue                            # nothing on this row: try the next one
            c = float(np.clip(c, 0, self.w - 1))
            centers.append((c, r))
            ref = c                                 # next (farther) row searches around here
        self.centers = centers
        return centers

    # --------------------------------------------------------------------- control
    def __call__(self, frame):
        centers = self.find_center(frame)
        if not centers:
            self.wheel, self.speed = 50.0, 0.0     # lane lost -> stop (SRS FR-11)
            return self.wheel, self.speed
        xs = np.array([c[0] for c in centers])
        # Weight farther rows more: they anticipate curves.
        weights = np.linspace(1.0, 2.0, len(xs))
        err = float(np.average((xs - self.w / 2) / (self.w / 2), weights=weights))
        d_err = err - self.prev_err
        self.prev_err = err
        steer = np.clip(self.kp * err + self.kd * d_err, -1, 1)
        self.wheel = float(50 + 50 * steer)
        curve = min(1.0, abs(err) * 2)
        self.speed = float(self.max_speed - (self.max_speed - self.min_speed) * curve)
        return self.wheel, self.speed

    # --------------------------------------------------------------------- overlay
    def annotate(self, frame):
        """Draw the lane center (yellow) and Wheel / Speed on a copy of the frame."""
        out = frame.copy()
        pts = np.array(self.centers, np.int32)
        if len(pts) > 1:
            cv2.polylines(out, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(out, tuple(int(v) for v in p), 3, (0, 255, 255), -1)
        draw_controls(out, self.wheel, self.speed)
        return out


def draw_controls(img, wheel, speed):
    """'Wheel: 55%  Speed: 60%' text overlay (as in the assignment example)."""
    h, w = img.shape[:2]
    scale = max(0.4, w / 640)
    for i, txt in enumerate([f"Wheel: {wheel:.0f}%", f"Speed: {speed:.0f}%"]):
        org = (int(w * 0.70), int(h * 0.80) + i * int(22 * scale))
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (60, 220, 60), 1, cv2.LINE_AA)
