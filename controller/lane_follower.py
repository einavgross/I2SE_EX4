"""Autonomous lane follower: follows the black DASHED middle line. FPV frame -> (wheel %, speed %).

Uses only the camera image (no simulator ground truth), so the same code can run on the
real car's video once the camera geometry is measured.

Why only the dashed line: the two solid edge lines look alike, so a controller that also
steers by the edges can lock onto the wrong line when the car is off-center. The dashed
line is unique (short, separate dashes), so following it is unambiguous.

Pipeline (each frame):
  1. Bird's-eye view: warp the frame onto the ground (top-down, 3 px per cm) with the
     camera homography, so sizes can be measured in cm.
  2. Dark blobs: threshold the black paint and find connected blobs.
  3. Dashes only: keep blobs the size of a dash (about 1 x 4 cm). The solid edge lines are
     long and run out of the camera's view, so they are dropped; so is the dark floor.
  4. Chain the dashes from the car outward (each next dash a few cm further, roughly in
     the same direction): this chain is the lane center.
  5. Target: the point on the chain `lookahead_cm` from the car.
  6. PD control: Wheel from the angle to the target (and its rate of change);
     Speed drops when the target angle or the turn ahead is large. No reverse.
"""
import math
from dataclasses import replace

import cv2
import numpy as np

from sim.camera import CameraParams, FPVCamera

YELLOW = (0, 255, 255)  # BGR


class LaneFollower:
    def __init__(self, camera=None, fps=30,
                 # bird's-eye window (cm from the rear axle) and resolution
                 near_cm=8.0, far_cm=60.0, half_span_cm=35.0, bev_px_per_cm=3.0,
                 # dash detection
                 dark_ratio=0.55, dash_len_cm=(1.5, 8.0), dash_max_width_cm=3.0,
                 dash_area_cm2=(1.0, 10.0),
                 # chaining
                 start_max_cm=30.0, link_cm=(2.0, 16.0), link_max_turn_deg=55.0,
                 # control
                 lookahead_cm=28.0, kp=1.1, kd=0.06,
                 max_speed=30.0, min_speed=30.0, slow_angle_deg=30.0, slow_turn_deg=90.0,
                 lost_timeout_s=0.5):
        cam = replace(camera or CameraParams(), noise_std=0, blur=0)
        self.cam_w, self.cam_h = cam.width, cam.height
        self.H_ground = FPVCamera(cam).homography(0.0, 0.0, 0.0, 1.0)  # (fwd, right) cm -> px
        self.dt = 1.0 / fps
        self.near, self.far, self.span, self.s = near_cm, far_cm, half_span_cm, bev_px_per_cm
        self.dark_ratio = dark_ratio
        self.dash_len, self.dash_w, self.dash_area = dash_len_cm, dash_max_width_cm, dash_area_cm2
        self.start_max, self.link, self.link_turn = start_max_cm, link_cm, link_max_turn_deg
        self.lookahead, self.kp, self.kd = lookahead_cm, kp, kd
        self.max_speed, self.min_speed = max_speed, min_speed
        self.slow_angle, self.slow_turn = slow_angle_deg, slow_turn_deg
        self.lost_timeout = lost_timeout_s

        # Bird's-eye pixel (col, row) -> ground (fwd, right). Row 0 = far, col 0 = left.
        s = self.s
        A = np.array([[0, -1 / s, self.far], [1 / s, 0, -self.span], [0, 0, 1]])
        self.M = self.H_ground @ A                      # bird's-eye pixel -> image pixel
        self.bev_size = (int(2 * self.span * s), int((self.far - self.near) * s))
        ones = np.full((self.cam_h, self.cam_w), 255, np.uint8)
        visible = self._warp(ones, border=0) > 200
        # Blobs touching the edge of what the camera sees may be cut-off solid lines.
        self.edge_zone = ~cv2.erode(visible.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        self.edge_zone[:3, :] = True                    # far end of the window
        self.visible = visible
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.wheel, self.speed = 50.0, 0.0
        self.path = None            # dash centers (fwd, right) in cm, near -> far
        self.dashes = np.empty((0, 2))
        self.prev_angle = 0.0
        self.lost_time = 0.0
        self.target = None          # look-ahead point (fwd, right)

    def _warp(self, img, border=255):
        return cv2.warpPerspective(img, self.M, self.bev_size,
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=border)

    def _bev_to_ground(self, cols, rows):
        return np.column_stack([self.far - rows / self.s, cols / self.s - self.span])

    def _ground_to_image(self, pts):
        H = self.H_ground
        g = np.asarray(pts) @ H[:, :2].T + H[:, 2]
        return g[:, :2] / g[:, 2:3]

    # ------------------------------------------------------------- perception
    def find_dashes(self, frame):
        """Centers (fwd, right) in cm of the dash-shaped dark blobs in the frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        bev = self._warp(gray)
        seen = bev[self.visible]
        white = float(np.percentile(seen[::7], 90)) if seen.size else 255.0
        dark = ((bev < self.dark_ratio * white) & self.visible).astype(np.uint8)

        n, labels, stats, cents = cv2.connectedComponentsWithStats(dark, connectivity=8)
        if n <= 1:
            return np.empty((0, 2))
        cut = np.zeros(n, bool)
        cut[np.unique(labels[self.edge_zone & (dark > 0)])] = True   # touches view edge
        s, s2 = self.s, self.s ** 2
        w, h, area = stats[:, cv2.CC_STAT_WIDTH] / s, stats[:, cv2.CC_STAT_HEIGHT] / s, \
            stats[:, cv2.CC_STAT_AREA] / s2
        length = np.hypot(w, h)                         # bounding-box diagonal
        width = area / np.maximum(length, 1e-6)         # mean thickness of the blob
        dash_like = ((length >= self.dash_len[0]) & (length <= self.dash_len[1]) &
                     (width <= self.dash_w) & (area >= self.dash_area[0]) &
                     (area <= self.dash_area[1]))
        dash_like[0] = False                            # label 0 = background
        ok = dash_like & ~cut
        if not ok.any():
            # Fallback (car far off the line): dash-sized blobs at the edge of the view.
            # They might be cut-off pieces of a solid line, so they are used only when no
            # complete dash is visible - enough to steer back until real dashes appear.
            ok = dash_like
        c = cents[ok]
        return self._bev_to_ground(c[:, 0], c[:, 1])

    def chain(self, dashes):
        """Link dashes into the middle line, starting next to the car."""
        if len(dashes) == 0:
            return None
        dist = np.hypot(dashes[:, 0], dashes[:, 1])
        cand = np.flatnonzero(dist < self.start_max)
        if cand.size == 0:
            return None
        if self.path is not None:                       # continuity with the last frame
            ref = self.path[0]
            i = int(cand[np.argmin(np.hypot(*(dashes[cand] - ref).T))])
            if np.hypot(*(dashes[i] - ref)) > 10:       # jumped: fall back to the nearest
                i = int(cand[np.argmin(dist[cand])])
        else:
            i = int(cand[np.argmin(dist[cand])])
        path = [dashes[i]]
        used = {i}
        u = dashes[i] / (dist[i] + 1e-9)                # first direction: away from the car
        if self.path is not None and len(self.path) > 1:
            d = self.path[1] - self.path[0]
            u = d / (math.hypot(*d) + 1e-9)
        cos_max = math.cos(math.radians(self.link_turn))
        while True:
            v = dashes - path[-1]
            L = np.hypot(v[:, 0], v[:, 1])
            cosang = (v @ u) / np.maximum(L, 1e-9)
            ok = (L >= self.link[0]) & (L <= self.link[1]) & (cosang >= cos_max)
            ok[list(used)] = False
            if not ok.any():
                break
            j = int(np.flatnonzero(ok)[np.argmin(L[ok])])
            u_new = v[j] / L[j]
            u = 0.5 * u + 0.5 * u_new
            u /= math.hypot(*u)
            path.append(dashes[j])
            used.add(j)
        return np.array(path)

    def detect(self, frame):
        self.dashes = self.find_dashes(frame)
        self.path = self.chain(self.dashes)
        return self.path is not None

    # ---------------------------------------------------------------- control
    def __call__(self, frame):
        if not self.detect(frame):
            self.lost_time += self.dt
            self.target = None
            if self.lost_time > self.lost_timeout:     # line lost -> stop (SRS FR-11)
                self.speed = 0.0
            else:                                       # brief loss: hold wheel, slow down
                self.speed = min(self.speed, self.min_speed)
            return self.wheel, self.speed
        self.lost_time = 0.0

        # Target: the point on the dash chain `lookahead` cm from the car.
        pts = self.path
        dist = np.hypot(pts[:, 0], pts[:, 1])
        k = int(np.argmax(dist >= self.lookahead)) if np.any(dist >= self.lookahead) else -1
        if k > 0:                                       # interpolate between two dashes
            a, b = pts[k - 1], pts[k]
            da, db = dist[k - 1], dist[k]
            t = (self.lookahead - da) / max(db - da, 1e-6)
            fwd, right = a + np.clip(t, 0, 1) * (b - a)
        else:
            fwd, right = pts[k]
        self.target = (float(fwd), float(right))
        angle = math.degrees(math.atan2(right, max(fwd, 1e-6)))   # + = target to the right
        d_angle = (angle - self.prev_angle) / self.dt
        self.prev_angle = angle
        self.wheel = float(np.clip(50 + self.kp * angle + self.kd * d_angle, 0, 100))

        # Slow down for a large target angle or a sharp turn along the dash chain.
        turn = 0.0
        if len(pts) >= 3:
            seg = np.diff(pts, axis=0)
            hd = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
            turn = abs(hd[-1] - hd[0])
        slow = min(1.0, max(abs(angle) / self.slow_angle, turn / self.slow_turn))
        self.speed = float(self.max_speed - (self.max_speed - self.min_speed) * slow)
        return self.wheel, self.speed

    # ---------------------------------------------------------------- overlay
    def annotate(self, img, draw_text=True):
        """Draw the followed middle line (yellow) + Wheel/Speed on img (any zoom). In place."""
        scale = img.shape[1] / self.cam_w
        if self.path is not None:
            pts = self._ground_to_image(self.path) * scale
            if len(pts) > 1:
                cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, YELLOW,
                              max(2, int(3 * scale)), cv2.LINE_AA, 4)
            for p in pts:
                cv2.circle(img, (int(p[0]), int(p[1])), max(2, int(2 * scale)), YELLOW, -1)
        if self.target is not None:
            tx, ty = self._ground_to_image([self.target])[0] * scale
            cv2.circle(img, (int(tx), int(ty)), max(3, int(5 * scale)), YELLOW, 2, cv2.LINE_AA)
        if draw_text:
            draw_controls(img, self.wheel, self.speed)
        return img


def draw_controls(img, wheel, speed):
    """'Wheel: 55%  Speed: 60%' text overlay (as in the assignment example)."""
    h, w = img.shape[:2]
    scale = max(0.4, w / 640)
    for i, txt in enumerate([f"Wheel: {wheel:.0f}%", f"Speed: {speed:.0f}%"]):
        org = (int(w * 0.70), int(h * 0.80) + i * int(22 * scale))
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (60, 220, 60), 1, cv2.LINE_AA)
