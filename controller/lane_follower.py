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
  search=False (a recorded video, where the commands are never applied): no memory, no
  turning around, no searching. After `hold_s` without the line it stops.

  dead_reckoning=False (the real car: its motion does not follow the nominal model, and
  the remembered points led to phantom U-turns): it searches with the camera only, no
  memory and no turning around:
  1. LAST SIDE: the line left the view on the side it was last seen (the car overshot a
     curve, or drifted). Turn that way (`side_wheel` from center) for `side_turn_s`.
  2. LIMIT LINES: as above.
  3. SCAN by time: full lock toward the last side for `scan_turn_s`, then straight for
     `scan_straight_s`, repeat.
  With search_timeout_s=inf it never gives up (only the e-stop stops it).

Region of interest (ROI): `roi=(x0, y0, x1, y1)`, fractions of the frame. Only that
crop of each frame is read (the room above the track - tables, people - and noise at the
bottom are never looked at). The crop's offset is part of the warp onto the ground, so
everything the follower finds is in ground cm, and the overlay is drawn on the FULL frame
through the full-frame homography: it stays aligned. The ROI's edges count as the edge of
the view, so a dash cut by the ROI is not taken for a whole one. If the ROI's top is
nearer than the look-ahead point, the look-ahead (and the chain's start) is pulled in.

Walls - never cross a solid line (walls=True, guard_cm; the real car):
  - Bottom-up scan: every frame the bird's-eye view is scanned row by row from the bottom
    (nearest the car) up. The first solid-line pixel left of the car and right of it start
    the left and right walls; each wall is then followed up, row by row, staying on the
    same line. Dash-sized blobs never count, nor long blobs lying along the dashed line.
  - Guard: before any command is sent (following, holding, searching), the arc the car
    would drive with that Wheel (bicycle model, `car`) is checked against the walls, grown
    by `guard_margin_cm`, for `guard_cm` ahead. If it touches one, the nearest Wheel whose
    arc stays clear is sent instead; if none is clear, the one with the most room, slower.
  - No dashes but a wall in view: follow half a lane in from it, on the car's side
    (FOLLOW WALL), instead of driving to it.

Clutter beyond the limits (the real car: chairs, shoes, boxes, the floor, other loops of
the track). Three filters, all off by default:
  - mat: only dashes on the mat (`mat_hsv`, its colour range; the pink mat) and solid
    lines next to it count. Everything on the floor is ignored.
  - lane: with walls on, the dashed line never crosses a solid line: the first dash must be
    seen from the car without looking across one, and no link between two dashes may cross
    one (clutter or another loop's dashes beyond a limit line are never followed; a
    straight sight line would also drop the line's own dashes round a curve).
  - turning: the farther the wheel is turned, the shorter the window the dashes are taken
    from (`far_cm` straight, `turn_far_cm` at full lock): in a turn the camera looks off
    the track, at whatever is beyond the outer limit.

Smooth turns (the real car: sharp turns whipped the camera off the track). Applied to every
command, whatever the state (following, holding, searching, guarded):
  - slew limit: the Wheel moves at most `wheel_step` % per frame (2x that when the guard
    steers away from a wall);
  - speed in turns: the real speed (the part of Speed above `speed_deadband`, where the
    motor starts to move the car) is scaled down with the larger of the steering (commanded
    or still being reached) and the curve of the line ahead - by `turn_slow` at full lock
    or a `slow_turn` curve - and never below `min_move_speed`.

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
ROI_COLOR = (200, 200, 200)    # BGR (light grey) - region of interest box
GUARD_BACK_CM = 0.0            # the guard map reaches down to the rear axle
GUARD_FROM_CM = 7.0            # arcs are checked from here (the car's nose) on
GUARD_EXTEND_CM = 5.0          # walls are extended at most this far into the blind zone
GUARD_SWING = 40.0             # the guard moves the Wheel at most this far from the command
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
                 search=True, dead_reckoning=True, side_wheel=35.0, side_turn_s=1.5,
                 scan_turn_s=2.5,
                 # left / right limits (solid lines)
                 lane_width_cm=22.0, limit_hold_s=1.5,
                 # region of interest: (x0, y0, x1, y1) as fractions of the frame
                 roi=(0.0, 0.0, 1.0, 1.0),
                 # walls: never cross a solid line
                 walls=False, guard_cm=None, guard_margin_cm=3.0,
                 # clutter beyond the limits
                 mat_hsv=None, turn_far_cm=None, wall_min_len_cm=12.0,
                 # smooth turns: Wheel slew per frame, speed scaled down in turns
                 wheel_step=None, turn_slow=0.0, min_move_speed=0.0, speed_deadband=0.0):
        cam = replace(camera or CameraParams(), noise_std=0, blur=0)
        self.car = car or CarParams()        # nominal car model, for dead reckoning only
        self.hold_s, self.search_speed, self.search_kp = hold_s, search_speed, search_kp
        self.reach, self.edge_min_len = reach_cm, edge_min_len_cm
        self.scan_straight_s, self.search_timeout = scan_straight_s, search_timeout_s
        # search=False (e.g. a recorded video, where the commands are never applied, so
        # dead reckoning means nothing): when the line is lost just hold the last command.
        self.search_enabled = search
        # The memory / U-turn need dead reckoning; without it the search uses the camera only.
        self.use_memory = search and dead_reckoning
        self.side_wheel, self.side_turn_s, self.scan_turn_s = side_wheel, side_turn_s, scan_turn_s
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
        self.set_roi_box(roi)
        # Bird's-eye pixel -> ROI-crop pixel: the full-frame mapping, then minus the crop's corner.
        x0, y0 = self.roi_px[:2]
        self.M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float) @ self.H_ground @ A
        self.bev_size = (int(2 * self.span * s), int((self.far - self.near) * s))
        ones = np.full((self.roi_px[3] - y0, self.roi_px[2] - x0), 255, np.uint8)
        visible = self._warp(ones, border=0) > 200
        # Blobs touching the edge of what the camera sees may be cut-off solid lines.
        self.edge_zone = ~cv2.erode(visible.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        self.edge_zone[:3, :] = True                    # far end of the window
        self.visible = visible
        self._fit_to_roi()
        self.walls_on, self.guard_cm, self.guard_margin = walls, guard_cm, guard_margin_cm
        # mat_hsv: ((h_lo, h_hi), ...) hue ranges (OpenCV 0..179), s_min, v_min
        self.mat_hsv, self.turn_far = mat_hsv, turn_far_cm
        self.wall_min_len = wall_min_len_cm             # shorter dark lines may be long dashes
        self.wheel_step, self.turn_slow, self.min_move = wheel_step, turn_slow, min_move_speed
        self.speed_deadband = speed_deadband            # Speed % at which the car starts to move
        self.path_turn = 0.0                            # deg the line ahead turns (this frame)
        self.mat = None                                 # bird's-eye mask of the mat, this frame
        self.window_far = self.far                      # where dashes are taken up to, this frame
        self._make_arcs()
        self.reset()

    # ------------------------------------------------------------------ walls
    def _make_arcs(self):
        """Bird's-eye pixels of the arc the car drives for each Wheel value (guard)."""
        self.arc_wheels = np.arange(0.0, 100.1, 5.0)
        self.arcs = {}
        if not self.guard_cm:
            return
        step = 0.5
        arc_s = np.arange(GUARD_FROM_CM, self.guard_cm + step / 2, step)   # arc length, cm
        # Guard map: the bird's-eye rows, plus rows down to the rear axle (the ground under
        # and just ahead of the car, which the camera cannot see: the walls are extended there).
        self.map_size = (self.visible.shape[0] + int((self.near + GUARD_BACK_CM) * self.s), self.visible.shape[1])
        h, w = self.map_size
        for wheel in self.arc_wheels:
            k = math.tan(math.radians((wheel - 50) / 50 * self.car.max_steer_deg)) / self.car.wheelbase_cm
            if abs(k) < 1e-6:
                fwd, right = arc_s, np.zeros_like(arc_s)
            else:
                fwd, right = np.sin(k * arc_s) / k, (1 - np.cos(k * arc_s)) / k
            rows = np.round((self.far - fwd) * self.s).astype(int)
            cols = np.round((right + self.span) * self.s).astype(int)
            ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
            self.arcs[float(wheel)] = (arc_s, rows, cols, ok, np.column_stack([fwd, right]))
        margin = max(1, int(round(self.guard_margin * self.s)))
        self._grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))

    def _wall_mask(self):
        """Solid-line pixels in the bird's-eye view (not the dashed line)."""
        if self._edge_ids is None or not len(self._edge_ids) or self._labels is None:
            return None
        ids = self._edge_ids
        if self.walls_on or self.guard_cm:              # a wall is long: near the car a blurred
            ids = ids[self._lengths[ids] >= self.wall_min_len]   # dash can look 8-10 cm long
            if not len(ids):
                return None
        mask = np.isin(self._labels, ids)
        if self._dash_path is not None and len(self._dash_path):
            # Long blobs along the dashed line are merged dashes (blur), not walls.
            rows, cols = np.nonzero(mask)
            g = self._bev_to_ground(cols, rows)
            d = np.min(np.hypot(g[:, None, 0] - self._dash_path[None, :, 0],
                                g[:, None, 1] - self._dash_path[None, :, 1]), axis=1)
            mask[rows[d < 3.0], cols[d < 3.0]] = False
        return mask if mask.any() else None

    def scan_walls(self):
        """Nearest solid line on each side of the car, caught scanning from the bottom row up.

        The bird's-eye rows are scanned from the bottom (nearest the car) up; every solid line
        is caught at the first row it appears in, and the lines caught first (the nearest)
        are the walls. A line's side is not where it crosses the image, but which side of
        the line the car is on, looking along the line away from the car: in a curve the
        outer limit runs across in front of the car, and it is still the outer wall.
        """
        self.walls = {"left": None, "right": None}
        self._walls_mask = mask = self._wall_mask()
        if mask is None:
            return
        n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        found = {}
        for r in range(mask.shape[0] - 1, -1, -1):     # bottom (near) -> top (far)
            for i in np.unique(labels[r][labels[r] > 0]):
                if i in found:
                    continue
                found[i] = r
            if len(found) == n - 1:
                break
        best = {}
        for i, row in sorted(found.items(), key=lambda kv: -kv[1]):   # caught first = nearest
            rows, cols = np.nonzero(labels == i)
            pts = self._bev_to_ground(cols, rows)
            if len(pts) < 4 * self.s:
                continue
            dist = np.hypot(pts[:, 0], pts[:, 1])
            near = pts[np.argmin(dist)]
            local = pts[np.hypot(*(pts - near).T) < 5.0]
            if len(local) < 3:
                continue
            u = np.linalg.svd(local - local.mean(axis=0), full_matrices=False)[2][0]   # direction
            if u @ (pts.mean(axis=0) - near) < 0:      # along the line, away from the car
                u = -u
            if abs(u @ (pts.mean(axis=0) - near)) < 1.0 and u[0] < 0:
                u = -u
            if abs(near[1]) > 0.4 * abs(near[0]):       # clearly off to one side: that side
                side = "left" if near[1] < 0 else "right"
            else:                                       # across the front: the car's side of it
                cross = u[0] * (0 - near[1]) - u[1] * (0 - near[0])
                side = "left" if cross > 0 else "right"
            line = self._trace(labels == i, rows, cols, int(np.argmin(dist)))
            if len(line) < 4:
                continue
            best.setdefault(side, line)                  # the first caught on each side
        self.walls.update(best)
        self._walls_mask = labels > 0 if (labels > 0).any() else None

    def _trace(self, blob, rows, cols, start):
        """The line as a polyline from its near end, following its shape (hooks, hairpins):
        pixels are ordered by their distance along the blob, every 1 cm."""
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        sub = blob[r0:r1, c0:c1].astype(np.uint8)
        reached = np.zeros_like(sub)
        reached[rows[start] - r0, cols[start] - c0] = 1
        step = np.full(sub.shape, -1, np.int32)
        step[reached > 0] = 0
        k3 = np.ones((3, 3), np.uint8)
        n = 0
        while True:                                     # grow along the blob, one pixel a step
            n += 1
            grown = cv2.dilate(reached, k3) & sub
            new = (grown > 0) & (reached == 0)
            if not new.any():
                break
            step[new] = n
            reached = grown
        d = step[rows - r0, cols - c0]
        ok = d >= 0
        pts = self._bev_to_ground(cols[ok], rows[ok])
        bins = (d[ok] / self.s).astype(int)             # every 1 cm along the line
        line = []
        for b in np.unique(bins):
            p = pts[bins == b]
            m = np.median(p, axis=0)
            if len(line) > 2 and np.max(np.hypot(*(p - m).T)) > 2.5:
                break                                   # the line splits (two lines touch): stop
            line.append(m)
        return np.array(line)

    @staticmethod
    def _side_of(line, q):
        """+ : q is left of the polyline (looking along it), - : right."""
        k = int(np.argmin(np.hypot(*(line - q).T)))
        a, b = (line[k], line[k + 1]) if k + 1 < len(line) else (line[k - 1], line[k])
        d = b - a
        return float(d[0] * (q[1] - a[1]) - d[1] * (q[0] - a[0]))

    def wall_free(self, wheel):
        """Arc length (cm) the car can drive with this Wheel before touching a wall."""
        arc_s, rows, cols, ok, _ = self.arcs[float(wheel)]
        grown = self._grown_walls
        if grown is None:
            return self.guard_cm
        hit = ok.copy()
        hit[ok] = grown[rows[ok], cols[ok]] > 0
        return float(arc_s[np.argmax(hit)]) if hit.any() else self.guard_cm

    def _guard_map(self, mask):
        """Walls on the guard map, grown by the margin. Each wall caught by the bottom-up scan
        is extended from its near end toward the car, through the ground the camera cannot see."""
        m = np.zeros(self.map_size, np.uint8)
        m[:mask.shape[0]] = mask
        for line in self.walls.values():
            if line is None or len(line) < 3:
                continue
            a, b = line[0], line[min(3, len(line) - 1)]     # direction of the first ~3 cm
            d = (a - b) / (np.hypot(*(a - b)) + 1e-9)
            if d[0] >= -0.2:                                # not running toward the car
                continue
            n = (a[0] - GUARD_FROM_CM) / -d[0]              # extend down to the car's nose
            if n <= 0:
                continue
            ext = np.array([a, a + min(n, GUARD_EXTEND_CM) * d])   # short: lines curve
            px = np.column_stack([(ext[:, 1] + self.span) * self.s, (self.far - ext[:, 0]) * self.s])
            cv2.polylines(m, [np.round(px).astype(np.int32)], False, 1, max(1, int(self.s)))
        return cv2.dilate(m, self._grow)

    def _guard(self, wheel, speed):
        """Change the command if its arc would cross a wall."""
        self.guarded = False
        mask = getattr(self, "_walls_mask", None)
        if not self.guard_cm or mask is None:
            return wheel, speed
        self._grown_walls = self._guard_map(mask)
        cmd = float(self.arc_wheels[np.argmin(np.abs(self.arc_wheels - wheel))])
        if self.wall_free(cmd) >= self.guard_cm:
            return wheel, speed
        free = np.array([self.wall_free(wh) for wh in self.arc_wheels])
        self.guarded = True
        # Near the command, and near the last Wheel sent (no flipping from lock to lock).
        cost = np.abs(self.arc_wheels - wheel) + 0.7 * np.abs(self.arc_wheels - self.wheel)
        near = np.abs(self.arc_wheels - wheel) <= GUARD_SWING   # no swing to the opposite lock
        free = np.where(near, free, -1.0)
        clear = free >= self.guard_cm
        if clear.any():                                 # the nearest clear Wheel
            return float(self.arc_wheels[clear][np.argmin(cost[clear])]), speed
        best = np.flatnonzero(free >= free.max() - 1.0)  # most room; slower, but keep moving
        return float(self.arc_wheels[best[np.argmin(cost[best])]]), min(speed, self.search_speed)

    # -------------------------------------------------------------------- ROI
    def set_roi_box(self, roi):
        x0, y0, x1, y1 = (float(v) for v in roi)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"ROI must be 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got {roi}")
        self.roi = (x0, y0, x1, y1)
        # pixels (left, top, right, bottom) of the crop in the full frame
        self.roi_px = (int(round(x0 * self.cam_w)), int(round(y0 * self.cam_h)),
                       max(int(round(x1 * self.cam_w)), int(round(x0 * self.cam_w)) + 1),
                       max(int(round(y1 * self.cam_h)), int(round(y0 * self.cam_h)) + 1))

    @property
    def roi_is_full(self):
        return self.roi_px == (0, 0, self.cam_w, self.cam_h)

    def crop(self, frame):
        """The part of a full frame the algorithm reads (a view, not a copy)."""
        x0, y0, x1, y1 = self.roi_px
        return frame[y0:y1, x0:x1]

    def roi_to_frame(self, pts):
        """ROI-crop pixel (x, y) -> full-frame pixel."""
        return np.asarray(pts, float) + self.roi_px[:2]

    def ground_to_roi(self, pts):
        """Ground (fwd, right) cm -> ROI-crop pixel (x, y)."""
        return self._ground_to_image(pts) - self.roi_px[:2]

    def _image_to_ground(self, px):
        """Full-frame pixel (x, y) -> ground (fwd, right) cm; None above the horizon."""
        g = np.linalg.solve(self.H_ground, [px[0], px[1], 1.0])
        return None if g[2] <= 0 else g[:2] / g[2]

    def _fit_to_roi(self):
        """How far ahead the ROI lets the car see; pull the look-ahead in if needed."""
        x0, y0, x1, _ = self.roi_px
        top = self._image_to_ground(((x0 + x1) / 2, y0))
        self.roi_far = self.far if top is None or top[0] <= 0 else min(self.far, float(top[0]))
        self.roi_notes = []
        if self.lookahead > 0.85 * self.roi_far:
            new = 0.85 * self.roi_far
            self.roi_notes.append(f"ROI top is {self.roi_far:.0f} cm ahead: look-ahead "
                                  f"{self.lookahead:.0f} -> {new:.0f} cm")
            self.lookahead = new
        if self.start_max > self.roi_far:
            self.start_max = self.roi_far

    def draw_roi(self, img, scale=None):
        """A thin box and an 'ROI' label where the algorithm looks (img: full frame, any zoom)."""
        if self.roi_is_full:
            return img
        scale = img.shape[1] / self.cam_w if scale is None else scale
        x0, y0, x1, y1 = (int(round(v * scale)) for v in self.roi_px)
        x1, y1 = min(x1, img.shape[1] - 1), min(y1, img.shape[0] - 1)
        layer = img.copy()
        cv2.rectangle(layer, (x0, y0), (x1, y1), ROI_COLOR, max(1, int(round(scale))), cv2.LINE_AA)
        f = max(0.4, 0.45 * scale)
        cv2.putText(layer, "ROI", (x0 + 6, y0 + int(18 * f / 0.45)), cv2.FONT_HERSHEY_SIMPLEX, f,
                    ROI_COLOR, max(1, int(round(scale))), cv2.LINE_AA)
        cv2.addWeighted(layer, 0.6, img, 0.4, 0, dst=img)    # subtle: 60 % opaque
        return img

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
        self.last_side = 1.0                          # +1 / -1: the line was last seen right / left
        self.walls = {"left": None, "right": None}    # (fwd, right) cm, near -> far
        self._walls_mask, self._grown_walls, self._dash_path = None, None, None
        self._labels = None
        self.guarded = False
        self.resume()

    def resume(self):
        """Start (or restart) autonomous control, keeping the memory of the line."""
        self.prev_angle = None      # no derivative on the first frame after a (re)start
        self.lost_time = 0.0
        self.search_time = 0.0
        self.scan_turned, self.scan_straight = 0.0, 0.0
        self.scan_time = 0.0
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
        if frame.shape[:2] != (self.cam_h, self.cam_w):
            raise ValueError(f"frame is {frame.shape[1]}x{frame.shape[0]}, expected "
                             f"{self.cam_w}x{self.cam_h} (the full frame; the ROI is cut here)")
        roi = self.crop(frame)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        bev = self._warp(gray)
        self.mat = self._mat_mask(roi) if self.mat_hsv and roi.ndim == 3 else None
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
        self._lengths = length
        if self.mat is not None:                        # on the mat only: the floor is ignored
            on_mat, near_mat = self.mat
            cx = np.clip(np.round(cents[:, 0]).astype(int), 0, on_mat.shape[1] - 1)
            cy = np.clip(np.round(cents[:, 1]).astype(int), 0, on_mat.shape[0] - 1)
            dash_like &= on_mat[cy, cx]
            if line_like.any():                         # solid lines: most pixels next to the mat
                share = np.bincount(labels.ravel(), weights=near_mat.ravel(), minlength=n) / \
                    np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
                line_like &= share >= 0.6
                self._edge_ids = np.flatnonzero(line_like)
        ok = dash_like & ~cut
        self.partial = not ok.any()                     # only cut-off dashes in view
        if self.partial:
            # Fallback (car far off the line): dash-sized blobs at the edge of the view.
            # They might be cut-off pieces of a solid line, so they are used only when no
            # complete dash is visible - enough to steer back until real dashes appear.
            ok = dash_like
        c = cents[ok]
        return self._bev_to_ground(c[:, 0], c[:, 1])

    def _mat_mask(self, roi):
        """(on, near): bird's-eye masks of the mat (holes - the lines on it - filled) and of
        the ground within 2.5 cm of it. None if the mat is not seen (light, colour)."""
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hues, s_min, v_min = self.mat_hsv
        hue = np.zeros(hsv.shape[:2], bool)
        for lo, hi in hues:
            hue |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
        pink = (hue & (hsv[..., 1] >= s_min) & (hsv[..., 2] >= v_min)).astype(np.uint8) * 255
        bev = cv2.warpPerspective(pink, self.M, self.bev_size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if bev[self.visible].mean() < 0.05:             # no mat in view: off the track, follow nothing
            empty = np.zeros_like(bev)
            return empty, empty
        r = int(round(2.0 * self.s))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        on = cv2.morphologyEx(bev.astype(np.uint8), cv2.MORPH_CLOSE, disk) > 0   # lines, dashes filled
        r2 = int(round(2.5 * self.s))
        near = cv2.dilate(bev.astype(np.uint8), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1))) > 0
        return on, near

    def _crosses_wall(self, a, b, grace=1.5):
        """True if the straight step a -> b (ground cm) runs across a solid line. The last
        `grace` cm before b are not checked (a dash may lie right next to a limit line)."""
        mask = self._walls_mask if self.walls_on else None
        if mask is None:
            return False
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = math.hypot(*(b - a))
        t = np.arange(0.0, max(L - grace, 0.0), 1.0 / self.s) / max(L, 1e-6)
        if not len(t):
            return False
        p = a + t[:, None] * (b - a)
        rows = np.round((self.far - p[:, 0]) * self.s).astype(int)
        cols = np.round((p[:, 1] + self.span) * self.s).astype(int)
        h, w = mask.shape
        ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        return bool(mask[rows[ok], cols[ok]].any())

    @staticmethod
    def _dist_to(line, q):
        return float(np.min(np.hypot(*(line - q).T)))

    def _window(self):
        """How far ahead dashes are taken from: shorter the more the wheel is turned."""
        if not self.turn_far:
            return self.far
        turn = min(1.0, abs(self.wheel - 50.0) / 50.0)
        return self.far - (self.far - self.turn_far) * turn

    def chain(self, dashes):
        """Link dashes into the middle line, starting next to the car."""
        if len(dashes) == 0:
            return None
        dist = np.hypot(dashes[:, 0], dashes[:, 1])
        cand = np.flatnonzero(dist < self.start_max)
        # The dashed line never crosses a limit line: a dash the car sees only across one
        # (clutter beyond the limits, another loop of the track) cannot start the line...
        cand = np.array([k for k in cand if not self._crosses_wall((0.0, 0.0), dashes[k])], int)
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
            j = None
            for k in np.flatnonzero(ok)[np.argsort(L[ok])]:   # ...nor link across one
                if not self._crosses_wall(path[-1], dashes[k]):
                    j = int(k)
                    break
            if j is None:
                break
            u_new = v[j] / L[j]
            u = 0.5 * u + 0.5 * u_new
            u /= math.hypot(*u)
            path.append(dashes[j])
            used.add(j)
        return np.array(path)

    def detect(self, frame):
        last = self.path
        dashes = self.find_dashes(frame)
        if self.walls_on or self.guard_cm:
            # Walls first (the dashed line of the last frame tells merged dashes from walls),
            # then only the dashes between them count.
            self._dash_path = last if self.state.startswith("FOLLOW") else None
            self.scan_walls()
        self.window_far = self._window()
        if len(dashes):                                 # turning: a shorter window
            dashes = dashes[np.hypot(dashes[:, 0], dashes[:, 1]) <= self.window_far]
        self.dashes = dashes
        self.path = self.chain(self.dashes)
        if self.path is not None and len(self.path) < self.min_dashes:
            self.path = None                            # too short to be sure it is the line
        self._dash_path = self.path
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

    def center_from_limits(self, limits=None):
        """Lane center half a lane in from the limits (their mean where both are seen)."""
        half = self.lane_width / 2
        limits = self.limits if limits is None else limits
        left, right = limits["left"], limits["right"]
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
        side = float(np.mean(self.path[:, 1]))          # where the line is: right (+) / left (-)
        if abs(side) > 1.0:
            self.last_side = math.copysign(1.0, side)
        # Trust a sighting only when it is clearly the dashed line, close to the car's
        # heading line: 3+ complete dashes. Off-track glimpses must not corrupt the memory.
        sure = (len(self.path) >= 3 and not self.partial and abs(self.path[0][1]) < 10)
        pts = self._to_odo(self.path)
        d = pts[-1] - pts[0] if len(pts) > 1 else np.array([math.cos(self.odo[2]),
                                                             math.sin(self.odo[2])])
        d = d / (math.hypot(*d) + 1e-9)
        wrong = False
        if self.use_memory and self.memory and len(self.path) >= 3:   # same direction?
            mem = np.array(self.memory)
            near = np.hypot(*(mem[:, :2] - pts[0]).T) < 15
            if near.any():
                wrong = float(mem[near, 2:].mean(axis=0) @ d) < -0.3
        if sure and not wrong and self.use_memory:      # remember where (and which way)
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
        elif self.walls_on and (center := self.center_from_limits(self.walls)) is not None:
            self.path = center                          # keep half a lane in from the wall
            wheel, speed = self._follow("FOLLOW WALL")
        else:
            wheel, speed = self._search(turned)
        if not self.state.startswith("FOLLOW"):
            self.path_turn = 0.0
        wheel, speed = self._guard(wheel, speed)
        wheel, speed = self._smooth(wheel, speed)
        self.wheel, self.speed = wheel, speed
        self.last_cmd = (wheel, speed)
        return wheel, speed

    def turn_amount(self, wanted, wheel):
        """0 (straight) .. 1 (full lock, or a `slow_turn` curve ahead)."""
        steer = max(abs(wanted - 50.0), abs(wheel - 50.0)) / 50.0
        return min(1.0, max(steer, self.path_turn / self.slow_turn))

    def _smooth(self, wheel, speed):
        """Slew-limit the Wheel and slow down in turns (every state)."""
        wanted = wheel
        if self.wheel_step:
            step = self.wheel_step * (2.0 if self.guarded else 1.0)
            sent = self.last_cmd[0]                     # what the car got last frame
            wheel = float(np.clip(wheel, sent - step, sent + step))
        if self.turn_slow and speed > 0:
            # The car's real speed grows with (Speed - dead band): scale that part.
            db = min(self.speed_deadband, self.max_speed)
            cap = db + (self.max_speed - db) * (1.0 - self.turn_slow * self.turn_amount(wanted, wheel))
            speed = min(speed, max(cap, self.min_move))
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

        # 1 (camera only). Turn toward the side where the line was last seen.
        if not self.use_memory and self.search_time <= self.side_turn_s:
            self.state = "SEARCH: last side"
            self.target = None
            return 50.0 + self.last_side * self.side_wheel, self.search_speed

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
        if not self.use_memory:                         # no odometry: turn / straight by time
            self.scan_time = (self.scan_time + self.dt) % (self.scan_turn_s + self.scan_straight_s)
            if self.scan_time < self.scan_turn_s:
                return 50.0 + self.last_side * 50.0, self.search_speed
            return 50.0, self.search_speed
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
        self.path_turn = turn
        slow = min(1.0, max(abs(angle) / self.slow_angle, turn / self.slow_turn))
        self.speed = float(self.max_speed - (self.max_speed - self.min_speed) * slow)
        return self.wheel, self.speed

    # ---------------------------------------------------------------- overlay
    def _drawable(self, pts):
        """Ground points that project sensibly into the picture (ahead, inside the window)."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        ok = (pts[:, 0] > self.near) & (pts[:, 0] < self.far + 5) & (np.abs(pts[:, 1]) < self.span + 5)
        pts = pts[ok]
        if len(pts):                                    # and land near the picture
            px = self._ground_to_image(pts)
            pts = pts[(px[:, 0] > -0.5 * self.cam_w) & (px[:, 0] < 1.5 * self.cam_w) &
                      (px[:, 1] > 0) & (px[:, 1] < 1.5 * self.cam_h)]
        return pts

    def annotate(self, img, draw_text=True, draw_roi=True):
        """Draw the followed middle line (yellow) + Wheel/Speed on img (any zoom). In place.
        img is the FULL frame (or a resized copy); ground points are mapped onto it with the
        full-frame homography, so the lines stay aligned whatever ROI the algorithm read."""
        scale = img.shape[1] / self.cam_w
        if draw_roi:
            self.draw_roi(img, scale)
        for side, color in (("left", LEFT_COLOR), ("right", RIGHT_COLOR)):
            line = self.limits[side]
            if line is None:
                line = self.walls[side]                 # the wall caught by the bottom-up scan
            if line is not None:
                line = self._drawable(line)
            if line is not None and len(line) > 1:
                pts = self._ground_to_image(line) * scale
                cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, color,
                              max(2, int(2 * scale)), cv2.LINE_AA, 4)
        if self.turn_far and self.window_far < self.far - 1:   # turning: the shorter window
            arc = np.array([(self.window_far * math.cos(a), self.window_far * math.sin(a))
                            for a in np.linspace(-1.2, 1.2, 25)])
            arc = self._drawable(arc)
            if len(arc) > 1:
                px = self._ground_to_image(arc) * scale
                cv2.polylines(img, [np.round(px * 16).astype(np.int32)], False, ROI_COLOR, 1, cv2.LINE_AA, 4)
        path = None if self.path is None else self._drawable(self.path)
        if path is not None and len(path):
            pts = self._ground_to_image(path) * scale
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
        if self.guarded:                                # the arc it drives instead
            pts = self._ground_to_image(self.arcs[float(self.arc_wheels[np.argmin(np.abs(
                self.arc_wheels - self.wheel))])][4]) * scale
            pts = pts[(np.abs(pts) < 1e4).all(axis=1) & (self.arcs[float(self.arc_wheels[np.argmin(
                np.abs(self.arc_wheels - self.wheel))])][4][:, 0] > self.near)]
            if len(pts) > 1:
                cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, ORANGE,
                              max(1, int(2 * scale)), cv2.LINE_AA, 4)
        label = self.state + ("  GUARD" if self.guarded else "")
        if label != "FOLLOW":
            cv2.putText(img, label, (int(8 * scale), int(20 * scale)),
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
