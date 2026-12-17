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

Left and right limits (the solid lines): long thin dark blobs. Each is placed left or
right by its sideways distance from the dashed line (or, while the dashes are missing,
from last frame's lane center), and it must be about half a lane away. The lane width is
learned while both a limit and the dashes are seen. If the dashes disappear for a moment
(blur, glare, a worn dash) the lane center is taken half a lane in from the limits
(state FOLLOW LIMITS). Only for `limit_hold_s`: from off the track a lone line cannot be
told left from right, so after that the search below takes over.

Searching when the dashed line is lost (e.g. driven off the track by hand, then TAB).
The car does not know the map, so it only uses what a real car knows - its camera and
the commands it sent:
  - Dead reckoning: from the Wheel/Speed commands sent (in manual mode too) it estimates
    how it moved, and it remembers where it last saw the dashed line.
  1. GO BACK: drive to the nearest remembered line point (U-turn at full lock when that
     point is behind; there is no reverse). A point reached without seeing the line is
     forgotten.
  2. LIMIT LINES: no memory left, but a solid edge line is in view -> drive to it; the
     dashed line is half a lane further, so it comes into view.
  3. SCAN: nothing seen, nothing remembered -> circle at full lock to look all around,
     then drive straight a little, and circle again.
  As soon as dashes are visible again it follows them. After `search_timeout_s` without
  success it stops (Speed 0) for safety.
  search=False (the real car, where dead reckoning from the commands is not reliable): no
  memory, no turning around, no searching. After `hold_s` without the line it stops.

Noisy video (the real car): `min_dashes` ignores a "line" of fewer dashes (a lone dark
blob is often not a dash) and `wheel_rate` limits how fast the wheel may turn (%/s), so
one bad frame cannot swing it from lock to lock. Both are off by default (the
simulator's clean video).
"""
import math
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from sim.camera import CameraParams, FPVCamera
from sim.car import CarParams

YELLOW = (0, 255, 255)  # BGR
LEFT_COLOR = (255, 120, 40)    # BGR (blue) - left limit
RIGHT_COLOR = (60, 60, 255)    # BGR (red) - right limit
ORANGE = (0, 140, 255)  # BGR - search target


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
                 lookahead_cm=28.0, kp=1.1, kd=0.06, min_dashes=1, wheel_rate=math.inf,
                 max_speed=30.0, min_speed=30.0, slow_angle_deg=30.0, slow_turn_deg=90.0,
                 # search when the line is lost
                 car=None, hold_s=0.3, search_speed=25.0, search_kp=1.5, reach_cm=6.0,
                 edge_min_len_cm=8.0, scan_straight_s=1.5, search_timeout_s=30.0,
                 search=True,
                 # left / right limits (solid lines)
                 lane_width_cm=22.0, limit_hold_s=1.5):
        cam = replace(camera or CameraParams(), noise_std=0, blur=0)
        self.car = car or CarParams()        # nominal car model, for dead reckoning only
        self.hold_s, self.search_speed, self.search_kp = hold_s, search_speed, search_kp
        self.reach, self.edge_min_len = reach_cm, edge_min_len_cm
        self.scan_straight_s, self.search_timeout = scan_straight_s, search_timeout_s
        # search=False (e.g. a recorded video, where the commands are never applied, so
        # dead reckoning means nothing): when the line is lost just hold the last command.
        self.search_enabled = search
        self.cam_w, self.cam_h = cam.width, cam.height
        self.H_ground = FPVCamera(cam).homography(0.0, 0.0, 0.0, 1.0)  # (fwd, right) cm -> px
        self.dt = 1.0 / fps
        self.near, self.far, self.span, self.s = near_cm, far_cm, half_span_cm, bev_px_per_cm
        self.dark_ratio = dark_ratio
        self.dash_len, self.dash_w, self.dash_area = dash_len_cm, dash_max_width_cm, dash_area_cm2
        self.start_max, self.link, self.link_turn = start_max_cm, link_cm, link_max_turn_deg
        self.lookahead, self.kp, self.kd = lookahead_cm, kp, kd
        self.min_dashes, self.wheel_rate = min_dashes, wheel_rate
        self.max_speed, self.min_speed = max_speed, min_speed
        self.slow_angle, self.slow_turn = slow_angle_deg, slow_turn_deg
        self.lane_width0, self.limit_hold = lane_width_cm, limit_hold_s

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
        """Forget everything (e.g. the car was put somewhere else by hand)."""
        self.wheel, self.speed = 50.0, 0.0
        self.path = None            # dash centers (fwd, right) in cm, near -> far
        self.dashes = np.empty((0, 2))
        self.target = None          # look-ahead / search point (fwd, right)
        self.last_cmd = (50.0, 0.0)  # command actually sent last frame (for dead reckoning)
        self.odo = np.zeros(3)      # dead-reckoned pose (x, y, heading) since reset
        self.memory = deque(maxlen=400)  # (x, y, dir_x, dir_y): line seen, odometry frame
        self._edge_ids = None
        self._line_dir = np.array([1.0, 0.0])
        self.partial = False
        self.uturn = None           # direction to face after a U-turn (odometry frame)
        self.limits = {"left": None, "right": None}   # (fwd, right) cm, near -> far
        self.lane_width = self.lane_width0            # learned from the limits
        self.since_dashes = math.inf                  # s since the dashed line was seen
        self.resume()

    def resume(self):
        """Start (or restart) autonomous control, keeping the memory of the line."""
        self.prev_angle = None      # no derivative on the first frame after a (re)start
        self.lost_time = 0.0
        self.search_time = 0.0
        self.scan_turned, self.scan_straight = 0.0, 0.0
        self.state = "FOLLOW"

    def commanded(self, wheel, speed):
        """Tell the controller what was really sent to the car this frame (manual driving,
        e-stop...). Without this call it assumes its own last output was sent."""
        self.last_cmd = (float(wheel), float(speed))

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
            self._edge_ids = None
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
        # Solid limit lines (only used to search for the lane): long, thin blobs.
        line_like = (length >= self.edge_min_len) & (width <= self.dash_w)
        line_like[0] = False
        self._labels, self._edge_ids = labels, np.flatnonzero(line_like)
        ok = dash_like & ~cut
        self.partial = not ok.any()                     # only cut-off dashes in view
        if self.partial:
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
        if self.path is not None and len(self.path) > 1:  # first direction: as last frame
            d = self.path[1] - self.path[0]
            u = d / (math.hypot(*d) + 1e-9)
        else:                                           # ...or toward the nearest dash
            v = dashes - dashes[i]
            L = np.hypot(v[:, 0], v[:, 1])
            L[i] = np.inf
            j = int(np.argmin(L))
            if L[j] <= self.link[1]:
                u = v[j] / L[j]
                if u[0] < 0:                            # along the line, pointing forward
                    u = -u
            else:
                u = dashes[i] / (dist[i] + 1e-9)        # lone dash: away from the car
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
        last = self.path
        self.dashes = self.find_dashes(frame)
        self.path = self.chain(self.dashes)
        if self.path is not None and len(self.path) < self.min_dashes:
            self.path = None                            # too short to be sure it is the line
        self.find_limits(self.path if self.path is not None else last)
        return self.path is not None

    @staticmethod
    def _resample(line, step_cm=1.0):
        """Points every step_cm along a polyline, and the unit direction there."""
        seg = np.hypot(*np.diff(line, axis=0).T)
        s = np.concatenate([[0], np.cumsum(seg)])
        if s[-1] < 1e-6:
            return line[:1], np.array([[1.0, 0.0]])
        t = np.arange(0, s[-1] + step_cm / 2, step_cm)
        pts = np.column_stack([np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])])
        d = np.gradient(pts, axis=0) if len(pts) > 1 else np.diff(line[:2], axis=0)
        return pts, d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]

    def _side_distance(self, pts, line):
        """Distance of points from a polyline, at right angles to it (+ = right of it).
        Also True where the closest point is not an end (the point is alongside the line)."""
        c, u = self._resample(line)
        k = np.argmin((pts[:, None, 0] - c[None, :, 0]) ** 2 + (pts[:, None, 1] - c[None, :, 1]) ** 2, axis=1)
        d = pts - c[k]
        return u[k, 0] * d[:, 1] - u[k, 1] * d[:, 0], (k > 0) & (k < len(c) - 1)

    def _shift(self, line, cm):
        """The polyline moved cm to its right (negative = left), at right angles to it."""
        c, u = self._resample(line)
        return c + cm * np.column_stack([-u[:, 1], u[:, 0]])

    def find_limits(self, center):
        """Left / right solid lines, placed by their side of `center` (a lane center line)."""
        self.limits = {"left": None, "right": None}
        if center is None or self._edge_ids is None or not len(self._edge_ids):
            return
        rows, cols = np.nonzero(self._labels)
        ids = self._labels[rows, cols]
        keep = np.isin(ids, self._edge_ids)
        pts, ids = self._bev_to_ground(cols[keep], rows[keep]), ids[keep]
        if len(pts) > 3000:                             # enough to measure, and fast
            pick = np.linspace(0, len(pts) - 1, 3000).astype(int)
            pts, ids = pts[pick], ids[pick]
        off, alongside = self._side_distance(pts, center)
        half = self.lane_width / 2
        best = {}
        for i in self._edge_ids:
            mine = ids == i
            o = float(np.median(off[mine]))
            side = "right" if o > 0 else "left"
            miss = abs(abs(o) - half)
            if miss < 0.5 * half and miss < best.get(side, (math.inf,))[0]:
                beside = mine & alongside
                o_beside = float(np.median(off[beside])) if beside.sum() >= 5 else None
                best[side] = (miss, i, o_beside)
        for side, (_, i, o) in best.items():
            # The line's course: its pixels' median position along the center line, every 2 cm.
            p = pts[ids == i]
            c, _ = self._resample(center)
            k = np.argmin((p[:, None, 0] - c[None, :, 0]) ** 2 + (p[:, None, 1] - c[None, :, 1]) ** 2, axis=1)
            bins = k // 2
            self.limits[side] = np.array([np.median(p[bins == b], axis=0) for b in np.unique(bins)])
            if self.path is not None and o is not None:     # dashes alongside: learn the width
                self.lane_width = float(np.clip(0.9 * self.lane_width + 0.1 * 2 * abs(o),
                                                0.6 * self.lane_width0, 1.5 * self.lane_width0))

    def center_from_limits(self):
        """Lane center half a lane in from the limits (their mean where both are seen)."""
        half = self.lane_width / 2
        left, right = self.limits["left"], self.limits["right"]
        lines = []
        if left is not None and len(left) > 1:
            lines.append(self._shift(left, half))
        if right is not None and len(right) > 1:
            lines.append(self._shift(right, -half))
        if not lines:
            return None
        if len(lines) == 2:                             # both: the middle of the two estimates
            a, b = lines
            k = np.argmin(np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]), axis=1)
            lines = [(a + b[k]) / 2]
        center = lines[0]
        return center[np.argsort(np.hypot(center[:, 0], center[:, 1]))]   # near -> far

    # ------------------------------------------------- dead reckoning + memory
    def _dead_reckon(self):
        """Move the estimated pose by the command sent last frame (nominal car model)."""
        p, (wheel, speed) = self.car, self.last_cmd
        steer = math.radians((wheel - 50) / 50 * p.max_steer_deg)
        v = 0.0 if speed < p.speed_deadband else \
            (speed - p.speed_deadband) / (100 - p.speed_deadband) * p.max_speed_cms
        x, y, h = self.odo
        x += v * math.cos(h) * self.dt
        y += v * math.sin(h) * self.dt
        dh = v / p.wheelbase_cm * math.tan(steer) * self.dt
        self.odo = np.array([x, y, h + dh])
        return abs(dh)

    def _to_odo(self, pts):
        x, y, h = self.odo
        c, s = math.cos(h), math.sin(h)
        pts = np.asarray(pts)
        return np.column_stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c])

    def _to_car(self, pts):
        x, y, h = self.odo
        c, s = math.cos(h), math.sin(h)
        d = np.asarray(pts) - (x, y)
        return np.column_stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c])

    def _observe(self, frame):
        """Dead-reckon and look for the dashed line. Returns (found, wrong_way, turned)."""
        turned = self._dead_reckon()
        self.since_dashes += self.dt
        if not self.detect(frame):
            if self.since_dashes > self.limit_hold:     # too long: limits no longer trusted
                self.limits = {"left": None, "right": None}
            return False, False, turned
        self.since_dashes = 0.0
        # Trust a sighting only when it is clearly the dashed line, close to the car's
        # heading line: 3+ complete dashes. Off-track glimpses must not corrupt the memory.
        sure = (len(self.path) >= 3 and not self.partial and abs(self.path[0][1]) < 10)
        pts = self._to_odo(self.path)
        d = pts[-1] - pts[0] if len(pts) > 1 else np.array([math.cos(self.odo[2]),
                                                             math.sin(self.odo[2])])
        d = d / (math.hypot(*d) + 1e-9)
        wrong = False
        if self.search_enabled and self.memory and len(self.path) >= 3:   # same direction?
            mem = np.array(self.memory)
            near = np.hypot(*(mem[:, :2] - pts[0]).T) < 15
            if near.any():
                wrong = float(mem[near, 2:].mean(axis=0) @ d) < -0.3
        if sure and not wrong and self.search_enabled:  # remember where (and which way)
            self.memory.extend((x, y, d[0], d[1]) for x, y in pts)
        self._line_dir = d
        return True, wrong, turned

    def see(self, frame):
        """Manual mode: watch and remember the line (no control). Call commanded() too."""
        found = self._observe(frame)[0]
        if not found:
            self.path = self.center_from_limits()
        self.target = None

    # ---------------------------------------------------------------- control
    def __call__(self, frame):
        found, wrong_way, turned = self._observe(frame)
        if self.uturn is not None or (found and wrong_way):
            wheel, speed = self._turn_around(found, wrong_way)
        elif found:
            if not self.state.startswith("FOLLOW"):     # just re-found the line
                self.resume()
            wheel, speed = self._follow()
        elif (center := self.center_from_limits()) is not None:   # dashes missing for a moment
            self.path = center
            wheel, speed = self._follow("FOLLOW LIMITS")
        else:
            wheel, speed = self._search(turned)
        self.wheel, self.speed = wheel, speed
        self.last_cmd = (wheel, speed)
        return wheel, speed

    def _steer_to(self, target, speed):
        """Drive toward a point (fwd, right). Behind the car -> full lock (no reverse)."""
        fwd, right = target
        self.target = (float(fwd), float(right))
        angle = math.degrees(math.atan2(right, fwd))
        if abs(angle) > 90:
            wheel = 100.0 if right > 0 else 0.0
        else:
            wheel = float(np.clip(50 + self.search_kp * angle, 0, 100))
        return wheel, speed

    def _turn_around(self, found, wrong_way):
        """Back on the line but facing the wrong way: U-turn at full lock (no reverse)."""
        if self.uturn is None:
            self.uturn = -self._line_dir                # the direction we were racing
        h = self.odo[2]
        heading = np.array([math.cos(h), math.sin(h)])
        if (found and not wrong_way) or heading @ self.uturn > 0.8:
            self.uturn = None                           # facing the right way again
            self.resume()
            return self._follow() if found else (50.0, self.search_speed)
        self.state = "TURNING AROUND"
        self.target = None
        cross = heading[0] * self.uturn[1] - heading[1] * self.uturn[0]
        return (100.0 if cross >= 0 else 0.0), self.search_speed

    def _search(self, turned):
        self.lost_time += self.dt
        if self.lost_time <= self.hold_s:               # hold, slower
            self.state = "LOST"
            self.target = None
            return self.wheel, min(self.speed, self.search_speed)
        if not self.search_enabled:                     # no search: stop (SRS FR-11)
            self.state = "LOST - STOPPED"
            self.target = None
            return self.wheel, 0.0
        self.search_time += self.dt
        if self.search_time > self.search_timeout:     # give up safely (SRS FR-11)
            self.state = "SEARCH FAILED - STOPPED"
            self.target = None
            return 50.0, 0.0

        # 1. Go back to where the line was last seen.
        if self.memory:
            mem = np.array(self.memory)
            rel = self._to_car(mem[:, :2])
            dist = np.hypot(rel[:, 0], rel[:, 1])
            keep = dist > self.reach                    # reached, but no line there: forget
            if not keep.all():
                self.memory = deque(map(tuple, mem[keep]), maxlen=self.memory.maxlen)
                rel, dist = rel[keep], dist[keep]
            if len(rel):
                # Aim a bit further along the remembered line (in the race direction),
                # so the car rejoins it facing the right way.
                m = mem[keep][np.argmin(dist)]
                goal = self._to_car([m[:2] + 15.0 * m[2:]])[0]
                self.state = "SEARCH: going back"
                return self._steer_to(goal, self.search_speed)

        # 2. A solid limit line in view: drive to it (the dashed line is half a lane on).
        if self._edge_ids is not None and len(self._edge_ids):
            rows, cols = np.nonzero(np.isin(self._labels, self._edge_ids))
            pts = self._bev_to_ground(cols, rows)
            self.state = "SEARCH: limit lines"
            return self._steer_to(pts[np.argmin(np.hypot(pts[:, 0], pts[:, 1]))],
                                  self.search_speed)

        # 3. Scan: circle at full lock to look all around, then a short straight, repeat.
        self.state = "SEARCH: scanning"
        self.target = None
        if self.scan_turned < 2 * math.pi:
            self.scan_turned += turned
            return 100.0, self.search_speed
        self.scan_straight += self.dt
        if self.scan_straight >= self.scan_straight_s:
            self.scan_turned, self.scan_straight = 0.0, 0.0
        return 50.0, self.search_speed

    def _follow(self, state="FOLLOW"):
        self.state = state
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
        d_angle = 0.0 if self.prev_angle is None else (angle - self.prev_angle) / self.dt
        self.prev_angle = angle
        wheel = float(np.clip(50 + self.kp * angle + self.kd * d_angle, 0, 100))
        step = self.wheel_rate * self.dt                # the wheel may move this much per frame
        self.wheel = float(np.clip(wheel, self.wheel - step, self.wheel + step))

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
        for side, color in (("left", LEFT_COLOR), ("right", RIGHT_COLOR)):
            line = self.limits[side]
            if line is not None and len(line) > 1:
                pts = self._ground_to_image(line) * scale
                cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, color,
                              max(2, int(2 * scale)), cv2.LINE_AA, 4)
        if self.path is not None:
            pts = self._ground_to_image(self.path) * scale
            if len(pts) > 1:
                cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, YELLOW,
                              max(2, int(3 * scale)), cv2.LINE_AA, 4)
            for p in pts:
                cv2.circle(img, (int(p[0]), int(p[1])), max(2, int(2 * scale)), YELLOW, -1)
        if self.target is not None and self.target[0] > self.near:   # in view only
            tx, ty = self._ground_to_image([self.target])[0] * scale
            color = YELLOW if self.state.startswith("FOLLOW") else ORANGE
            if -1000 < tx < 10000 and -1000 < ty < 10000:
                cv2.circle(img, (int(tx), int(ty)), max(3, int(5 * scale)), color, 2, cv2.LINE_AA)
        if self.state != "FOLLOW":
            cv2.putText(img, self.state, (int(8 * scale), int(20 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, ORANGE, max(1, int(scale)), cv2.LINE_AA)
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
