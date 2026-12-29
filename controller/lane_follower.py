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

from controller.lane_state import LaneKalman, measure_line
from controller.light_filter import LightFilter
from controller.turn_meter import TurnMeter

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
                 lane_width_cm=22.0, limit_hold_s=1.5,
                 # smoothing (real car; off by default): the target angle is low-passed
                 # with time constant `target_tau_s`, and may move at most `target_jump_deg`
                 # per frame (`limits_jump_deg` while following the limits). A limits target
                 # more than `limits_max_dev_deg` from the current one is not trusted.
                 target_tau_s=0.0, target_jump_deg=math.inf, limits_jump_deg=None,
                 limits_max_dev_deg=math.inf, speed_rate=math.inf, d_tau_s=0.0,
                 hold_peak_s=None, fan_back_cm=None,
                 # where the dashed line may be (real car; off by default): the first dash
                 # within `start_max_right_cm` of the car's axis, no dash further than
                 # `dash_max_right_cm` to the side, only on the mat (`mat_hsv`), and a line
                 # of just 2 dashes not more than `cross_max_deg` across the car's heading
                 start_max_right_cm=None, dash_max_right_cm=None, mat_hsv=None, cross_max_deg=None,
                 light_filter=False,                # even out the light first (light_filter.py)
                 # lane topology and robust fitting (real car; see controller/tuning.py)
                 topology_max_wrong=None, fold_max_deg_per_cm=None, fit_huber_cm=None,
                 fit_for_control=False, kappa_max_per_cm=None, max_shift_cm=None, shift_max_age_s=0.3,
                 local_dark_ratio=None, local_bg_cm=4.0,
                 link_sharp_deg=None, link_sharp_cm=9.0, link_sharp_area_cm2=1.6,
                 shift_near_cm=None,
                 # curvature-aware control (real car; see controller/tuning.py CONTROL)
                 kappa_tau_s=None, kappa_jump_per_cm=math.inf, limits_kappa_jump_per_cm=None,
                 delta_u_max=None, k_kappa=None, pursuit_min_l_cm=1.0,
                 pursuit_max_l_cm=math.inf, extend_short_line=False,
                 line_memory_s=None, line_memory_reach_cm=8.0, line_memory_tol_cm=4.0,
                 across_start_cm=None, across_deg=60.0,
                 long_dash_cm=None, long_link_cm=14.0, long_link_deg=75.0,
                 long_link_from_cm=5.5, near_turn_cm=None, near_turn_deg=75.0, near_turn_ratio=0.75,
                 solid_piece_cm=None, solid_min_cm=12.0, follow_seen_s=None, follow_seen_cm=2.5,
                 # calm steering on straights (real car; tuning.py CONTROL)
                 straight_delay_s=None, straight_bend_deg=(10.0, 22.0), straight_reach_cm=30.0,
                 straight_yaw_gain=4.2, straight_wheel=42.5, straight_cms=30.0, straight_gain=1.0,
                 straight_wheel_max=(22.0, 28.0),
                 # covariance-gated hold when the line is lost (real car; tuning.py STATE)
                 p_max=None, p_max_frames=3, tau_track=None, track_near_cm=25.0, blend_s=0.0,
                 kf_q=(5.0, 100.0), kf_q_lost=(20.0, 150.0), kf_r=(2.0, 25.0), kf_gate=16.0,
                 kf_r_low_conf=3.0, kf_r_limits=4.0, log_events=False,
                 # safe recovery (real car; tuning.py RECOVERY)
                 reacq_frames=None, hold_decay_s=None, hold_smooth_s=0.15,
                 kf_max_heading_deg=None, flip_max_deg=None,
                 hold_peak_turn=False, hold_keep_s=0.0,
                 blind_turn_deg=None, blind_turn_max_s=4.0, blind_turn_min_rate=15.0,
                 turn_wide_dash_cm=None, turn_wide_start_cm=None, turn_wide_min=20.0):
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
        self.target_tau, self.target_jump = target_tau_s, target_jump_deg
        self.limits_jump = target_jump_deg if limits_jump_deg is None else limits_jump_deg
        self.limits_max_dev, self.speed_rate = limits_max_dev_deg, speed_rate
        self.d_tau = d_tau_s                            # low-pass of the derivative term
        # Lost hold: keep the hardest turn of the last `hold_peak_s` s, on the side the car
        # is turning (None: the last wheel). A misread just before the line was lost (a
        # damaged picture) cannot straighten the car in the middle of a turn.
        self.hold_peak = hold_peak_s
        # A chain whose dashes come back toward the car by more than this is not the lane
        # line (block edges of a damaged picture, a line across the view): not followed.
        self.fan_back = fan_back_cm
        self.start_max_right, self.dash_max_right = start_max_right_cm, dash_max_right_cm
        self.mat_hsv, self.cross_max = mat_hsv, cross_max_deg
        self.mat_fill_cm = 2.0                          # lines on the mat are filled over this
        self.cross_small = 1.6                          # cm^2: a dash this small may be a piece
        self.topology_max_wrong, self.fold_max = topology_max_wrong, fold_max_deg_per_cm
        self.fit_huber, self.fit_for_control = fit_huber_cm, fit_for_control
        self.kappa_max, self.max_shift, self.shift_max_age = kappa_max_per_cm, max_shift_cm, shift_max_age_s
        self.local_dark, self.local_bg = local_dark_ratio, local_bg_cm
        self.link_sharp, self.link_sharp_cm, self.link_sharp_area = link_sharp_deg, link_sharp_cm, link_sharp_area_cm2
        self.shift_near = shift_near_cm
        self.kappa_tau, self.kappa_jump = kappa_tau_s, kappa_jump_per_cm
        self.limits_kappa_jump = kappa_jump_per_cm if limits_kappa_jump_per_cm is None else limits_kappa_jump_per_cm
        self.delta_u_max, self.k_kappa = delta_u_max, k_kappa
        self.pursuit_min_l, self.pursuit_max_l = pursuit_min_l_cm, pursuit_max_l_cm
        self.extend_short_line = extend_short_line
        self.straight_delay, self.straight_bend = straight_delay_s, straight_bend_deg
        self.straight_reach, self.straight_yaw_gain = straight_reach_cm, straight_yaw_gain
        self.straight_wheel, self.straight_cms = straight_wheel, straight_cms
        self.straight_gain, self.straight_wheel_max = straight_gain, straight_wheel_max
        self.line_memory, self.line_memory_reach, self.line_memory_tol = \
            line_memory_s, line_memory_reach_cm, line_memory_tol_cm
        self.across_start, self.across_deg = across_start_cm, across_deg
        self.solid_piece, self.solid_min = solid_piece_cm, solid_min_cm
        self.long_dash, self.long_link, self.long_link_deg = long_dash_cm, long_link_cm, long_link_deg
        self.long_link_from = long_link_from_cm
        self.near_turn, self.near_turn_deg, self.near_turn_ratio = near_turn_cm, near_turn_deg, near_turn_ratio
        self.dash_lengths = None                        # cm, same order as the dashes
        self.follow_seen, self.follow_seen_tol = follow_seen_s, follow_seen_cm
        self.p_max, self.p_max_frames, self.tau_track = p_max, p_max_frames, tau_track
        self.track_near, self.blend_s = track_near_cm, blend_s
        self.kf_r_low_conf, self.kf_r_limits, self.log_events = kf_r_low_conf, kf_r_limits, log_events
        self.reacq_frames, self.hold_decay, self.hold_smooth = reacq_frames, hold_decay_s, hold_smooth_s
        self.kf_max_heading, self.flip_max = kf_max_heading_deg, flip_max_deg
        self.hold_peak_turn, self.hold_keep = hold_peak_turn, hold_keep_s
        self.blind_turn, self.blind_turn_max_s = blind_turn_deg, blind_turn_max_s
        self.blind_turn_min_rate = blind_turn_min_rate
        self.turn_meter = TurnMeter(cam)
        self.turn_wide_dash, self.turn_wide_start, self.turn_wide_min = \
            turn_wide_dash_cm, turn_wide_start_cm, turn_wide_min
        self.kf = LaneKalman(kf_q, kf_q_lost, kf_r, kf_gate)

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
        self.light_filter, self._light = light_filter, LightFilter(self.s, visible, mat_hsv)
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
        self.angle_f = None                           # filtered target angle (deg)
        self.kappa = self.kappa_f = None              # pure-pursuit curvature, raw / filtered (1/cm)
        self.path_dashes = None                       # the dash centers of the line (drawn)
        self.fit = None                               # robust fit of the line, every 1 cm
        self._prev_fit, self._fit_age = None, math.inf  # last accepted fit, odometry frame
        self._mem, self._mem_age = None, math.inf     # last long line seen, odometry frame
        self.rejected = None                          # why the last line was not followed
        self._recent = deque()                        # (time, wheel) while following
        self._sent = deque(maxlen=20)                 # (dt, wheel, speed) sent, newest last
        self.straightness = 0.0                       # 1 = driving on a straight, 0 = not
        self._clock = 0.0
        self.kf.reset()                               # step 3: held estimate of the line
        self.reason = None                            # why the line is not followed
        self._p_over = 0                              # frames with trace(P) > p_max
        self._blend = None                            # (wheel when re-found, time since)
        self._frame = None
        self._even = None                             # (frame, its evened-out top-down view)
        self.held = None                              # the held line while LOST (drawn)
        self._valid_run = 0                           # line frames in a row since a loss
        self._recovering = False                      # speed kept at v_min until reacq_frames
        self._wheel_s = None                          # smoothed wheel while following
        self._hold_wheel = None                       # ...as it was when the line was lost
        self.turn_meter.reset()
        self._new_blind_turn()
        self._prev_raw, self._flips = None, 0         # last target angle; flips rejected
        self.resume()

    def _new_blind_turn(self):
        self.blind_deg = 0.0                          # turned since the line was lost (+ = right)
        self._blind_s = 0.0                           # ...and for how long
        self._blind_unseen = 0                        # frames in a row the turn was not measured
        self._blind_over = False                      # stopped: not again until the line is back

    def resume(self):
        """Start (or restart) autonomous control, keeping the memory of the line."""
        self.prev_angle = None      # no derivative on the first frame after a (re)start
        self.d_angle_f = 0.0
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
    def _local_background(self, bev, white):
        """The mat's brightness around each pixel, without the lines on it: a closing wider
        than a line, then a blur. Outside the camera's view counts as mat, not as black."""
        k = max(3, int(round(self.local_bg * self.s)) | 1)
        img = np.where(self.visible, bev, white).astype(np.float32)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.blur(cv2.morphologyEx(img, cv2.MORPH_CLOSE, ker), (k, k))

    def _even_view(self, frame):
        """The top-down view in colour with its light evened out (once per frame)."""
        if self._even is None or self._even[0] is not frame:
            self._even = (frame, self._light.apply(self._warp(frame, (255, 255, 255))))
        return self._even[1]

    def find_dashes(self, frame):
        """Centers (fwd, right) in cm of the dash-shaped dark blobs in the frame."""
        if self.light_filter and frame.ndim == 3:
            bev = cv2.cvtColor(self._even_view(frame), cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            bev = self._warp(gray)
        seen = bev[self.visible]
        white = float(np.percentile(seen[::7], 90)) if seen.size else 255.0
        dark = ((bev < self.dark_ratio * white) & self.visible).astype(np.uint8)
        found = self._dash_blobs(dark, limits=True)
        if found is None:
            return np.empty((0, 2))
        c, areas, cut_ok, lengths = found
        if self.local_dark is not None:
            # Faint dashes (far, blurred, on a bright part of the mat): darker than the mat
            # around them, though not darker than the global threshold. Found in their own
            # mask and only added, so they never merge with the dashes and lines above.
            faint = ((bev < self.local_dark * self._local_background(bev, white)) &
                     self.visible).astype(np.uint8)
            more = self._dash_blobs(faint, limits=False)
            if more is not None and more[2].any():
                mc, ma, ml = more[0][more[2]], more[1][more[2]], more[3][more[2]]
                if len(c):
                    gap = np.hypot(mc[:, None, 0] - c[None, :, 0], mc[:, None, 1] - c[None, :, 1]).min(1)
                    new = gap > self.local_bg * self.s
                    mc, ma, ml = mc[new], ma[new], ml[new]
                c, areas, lengths = np.vstack([c, mc]), np.concatenate([areas, ma]), np.concatenate([lengths, ml])
                cut_ok = np.concatenate([cut_ok, np.ones(len(mc), bool)])
        self.partial = not cut_ok.any()                 # only cut-off dashes in view
        if not self.partial:
            # Fallback (car far off the line): dash-sized blobs at the edge of the view.
            # They might be cut-off pieces of a solid line, so they are used only when no
            # complete dash is visible - enough to steer back until real dashes appear.
            c, areas, lengths = c[cut_ok], areas[cut_ok], lengths[cut_ok]
        dashes = self._bev_to_ground(c[:, 0], c[:, 1])
        if self.solid_piece is not None and len(dashes):
            keep = ~self._solid_pieces(dashes)
            dashes, areas, lengths = dashes[keep], areas[keep], lengths[keep]
        self.dash_areas = areas                         # cm^2, same order as the dashes
        self.dash_lengths = lengths
        return dashes

    def _on_seen_line(self, dashes):
        """Which dashes lie on the middle line seen up to follow_seen s ago (moved with the
        car), and how far along it (index)."""
        if self.follow_seen is None or self._mem is None or self._mem_age > self.follow_seen:
            return np.zeros(len(dashes), bool), np.zeros(len(dashes), int)
        mem = self._to_car(self._mem)
        gap = np.hypot(dashes[:, None, 0] - mem[None, :, 0], dashes[:, None, 1] - mem[None, :, 1])
        return gap.min(axis=1) <= self.follow_seen_tol, gap.argmin(axis=1)

    def _solid_pieces(self, dashes):
        """True for the blobs that go on where a solid line ends: pieces of that line, not
        dashes. Ceiling lamps mirrored in the black line cut it into dash-size pieces, and the
        car took them for the middle line (race 2026-12-24 00:32, off the mat twice)."""
        piece = np.zeros(len(dashes), bool)
        if self._edge_ids is None or not len(self._edge_ids):
            return piece
        rows, cols = np.nonzero(np.isin(self._labels, self._edge_ids))
        pts, ids = self._bev_to_ground(cols, rows), self._labels[rows, cols]
        for i in self._edge_ids:
            p = pts[ids == i]
            a = p[np.argmax(np.hypot(*(p - p.mean(axis=0)).T))]     # the line's two ends
            b = p[np.argmax(np.hypot(*(p - a).T))]
            if np.hypot(*(b - a)) < self.solid_min:     # may be two dashes run together
                continue
            for tip in (a, b):
                d = np.hypot(*(p - tip).T)
                back = p[(d > 3.0) & (d < 6.0)]
                if not len(back):
                    continue
                u = tip - back.mean(axis=0)
                u /= math.hypot(*u) + 1e-9
                while True:                             # from piece to piece
                    v = dashes - tip
                    L = np.hypot(v[:, 0], v[:, 1])
                    on = (~piece) & (L <= self.solid_piece) & (v @ u >= 0.85 * L) & (L > 0.3)
                    if not on.any():
                        break
                    j = int(np.flatnonzero(on)[np.argmin(L[on])])
                    piece[j] = True
                    u = 0.5 * u + 0.5 * v[j] / L[j]
                    u /= math.hypot(*u)
                    tip = dashes[j]
        return piece

    def _dash_blobs(self, dark, limits):
        """Dash-sized blobs of a dark mask: BEV centers, areas (cm^2) and whether each is
        whole (does not touch the view edge). With limits, also keeps the long thin blobs
        (the solid limit lines) for find_limits. None when the mask is empty."""
        n, labels, stats, cents = cv2.connectedComponentsWithStats(dark, connectivity=8)
        if n <= 1:
            if limits:
                self._edge_ids = None
            return None
        cut = np.zeros(n, bool)
        cut[np.unique(labels[self.edge_zone & (dark > 0)])] = True   # touches view edge
        s, s2 = self.s, self.s ** 2
        w, h, area = stats[:, cv2.CC_STAT_WIDTH] / s, stats[:, cv2.CC_STAT_HEIGHT] / s, \
            stats[:, cv2.CC_STAT_AREA] / s2
        length = np.hypot(w, h)                         # bounding-box diagonal
        width = area / np.maximum(length, 1e-6)         # mean thickness of the blob
        longest = self.dash_len[1] if self.long_dash is None or not limits else self.long_dash
        dash_like = ((length >= self.dash_len[0]) & (length <= longest) &
                     (width <= self.dash_w) & (area >= self.dash_area[0]) &
                     (area <= self.dash_area[1] * np.maximum(length / self.dash_len[1], 1.0)))
        dash_like[0] = False                            # label 0 = background
        if limits:
            # Solid limit lines (only used to search for the lane): long, thin blobs.
            line_like = (length >= self.edge_min_len) & (width <= self.dash_w)
            line_like[0] = False
            self._labels, self._edge_ids = labels, np.flatnonzero(line_like)
        return cents[dash_like], area[dash_like], ~cut[dash_like], length[dash_like]

    def chain(self, dashes):
        """Link dashes into the middle line, starting next to the car."""
        if len(dashes) == 0:
            return None
        dist = np.hypot(dashes[:, 0], dashes[:, 1])
        near = dist < self.start_max
        # Long dashes (longer than usual, on tracks drawn that way): not everywhere, for a
        # piece of a border line can be as long. Only to go on where the line would end.
        lens = self.dash_lengths
        long = (np.asarray(lens) > self.dash_len[1] if self.long_dash is not None and lens is not None
                and len(lens) == len(dashes) else np.zeros(len(dashes), bool))
        # Long dashes also lie further apart: these may be linked over the wider gap.
        wide = np.asarray(lens) > self.long_link_from if long.size and self.long_dash is not None \
            and lens is not None and len(lens) == len(dashes) else long
        near &= ~long | self._on_seen_line(dashes)[0]   # the line starts with one only if it is
                                                        # on the line seen a moment ago
        if self.start_max_right is not None and self._tracking:   # the line starts ahead
            near &= self._within_side(dashes[:, 1], self.start_max_right, self.turn_wide_start)
        cand = np.flatnonzero(near)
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
        used, last = {i}, i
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
        # A sharp corner: when no dash continues a line of 2+ dashes, the next one may turn
        # more, if it is close and a full-size dash (pieces of a solid line are smaller).
        sharp = None
        if self.link_sharp is not None:
            areas = getattr(self, "dash_areas", None)
            big = (np.asarray(areas) >= self.link_sharp_area if areas is not None and
                   len(areas) == len(dashes) else np.zeros(len(dashes), bool))
            sharp = (big, math.cos(math.radians(self.link_sharp)))
        seen = None                                     # dashes on the line seen a moment ago
        if self.follow_seen is not None:
            seen, along = self._on_seen_line(dashes)
        while True:
            v = dashes - path[-1]
            L = np.hypot(v[:, 0], v[:, 1])
            cosang = (v @ u) / np.maximum(L, 1e-9)
            ok = (L >= self.link[0]) & (L <= self.link[1]) & (cosang >= cos_max) & ~long
            ok[list(used)] = False
            turn = np.zeros(len(dashes), bool)
            if self.near_turn is not None:
                # A corner: a dash close by, off to the side, comes before one much further
                # that only lies straight ahead (a piece of the border line across the end).
                turn = (L >= self.link[0]) & (L <= self.near_turn) & ~ok & \
                    (cosang >= math.cos(math.radians(self.near_turn_deg)))
                turn[list(used)] = False
                if ok.any() and turn.any() and L[turn].min() < self.near_turn_ratio * L[ok].min():
                    ok = turn
            if sharp is not None and not ok.any() and len(path) >= 2:   # only when the line
                # would end here, and its direction is known (2+ dashes)
                ok = (sharp[0] & (L >= self.link[0]) & (L <= self.link_sharp_cm) &
                      (cosang >= sharp[1]) & ~long)
            ok[list(used)] = False
            if wide.any() and not ok.any():             # the line would end here
                ok = ((long | (wide & wide[last])) & (L >= self.link[0]) & (L <= self.long_link) &
                      (cosang >= math.cos(math.radians(self.long_link_deg))))
                ok[list(used)] = False
                if ok.any():                            # but never over closer dashes
                    ok |= turn
            if seen is not None and seen[last]:
                on = seen & (along > along[last]) & (L >= self.link[0]) & (L <= self.link[1])
                on[list(used)] = False
                if on.any():                            # it goes on there, not straight ahead
                    ok = on
            if not ok.any():
                break
            j = int(np.flatnonzero(ok)[np.argmin(L[ok])])
            u_new = v[j] / L[j]
            u = 0.5 * u + 0.5 * u_new
            u /= math.hypot(*u)
            path.append(dashes[j])
            used.add(j)
            last = j
        return np.array(path)

    def detect(self, frame):
        last = self.path
        self.dashes = self._where_the_line_can_be(self.find_dashes(frame), frame)
        self.path = self.chain(self.dashes)
        if self.path is not None and len(self.path) < self.min_dashes:
            self.path = None                            # too short to be sure it is the line
        if self.path is not None and len(self.path) == 2 and self.cross_max is not None:
            d = self.path[1] - self.path[0]             # 2 small dashes side by side, across the
            k = [int(np.argmin(np.hypot(*(self.dashes - q).T))) for q in self.path]   # car:
            small = len(self.dash_areas) == len(self.dashes) and max(self.dash_areas[k]) < self.cross_small
            if small and math.degrees(math.atan2(abs(d[1]), d[0])) > self.cross_max:
                self.path = None                        # pieces of a solid line seen across
        self.path_dashes = self.path
        self._fit_age += self.dt
        if self.path is not None:
            self.path = self._sane_line(self.path)      # topology, fold, fit, curvature, jump
        if self.path is not None and self.fan_back is not None:
            d = np.hypot(self.path_dashes[:, 0], self.path_dashes[:, 1])
            if np.any(d < np.maximum.accumulate(d) - self.fan_back):   # comes back to the car
                self.path = None
        if self.path is not None and self.across_start is not None and self._tracking:
            pd = self.path_dashes                       # far off and across the car: another
            d = pd[-1] - pd[0]                          # part of the track, not this line
            if (math.hypot(*pd[0]) >= self.across_start and
                    abs(math.degrees(math.atan2(d[1], d[0]))) >= self.across_deg):
                self.rejected = "far_across"
                self.path = None
        if self.path is not None and self.flip_max is not None:
            self.path = self._not_an_outlier(self.path)
        self.find_limits(self.path if self.path is not None else last)
        self._check_topology()
        return self.path is not None

    def _not_an_outlier(self, path):
        """A line whose look-ahead point is outside the view (nearer than its near edge),
        or whose target flips to the other side by more than flip_max deg in one frame,
        is an artifact: rejected, but for at most 2 frames in a row (it may be real)."""
        fwd, right = self._lookahead_point(path)
        angle = math.degrees(math.atan2(right, max(fwd, 1e-6)))
        bad = None
        raw = self.path_dashes if self.path_dashes is not None else path
        if np.max(raw[:, 0]) - raw[-1, 0] > 3.0:       # comes back toward the car: a line
            self.rejected = "backward"                  # seen across it, not one to follow
            return None
        if fwd < self.near - 0.5:
            bad = "out_of_view"
        elif (self._prev_raw is not None and self.since_dashes <= 0.15 and
              angle * self._prev_raw < 0 and abs(angle - self._prev_raw) > self.flip_max):
            bad = "flipped"
        if bad is not None and self._flips < 2:
            self._flips += 1
            self.rejected = bad
            return None
        self._flips = 0
        self._prev_raw = angle
        return path

    # ------------------------------------------------ step 1: perception sanity
    @staticmethod
    def _turn_density(line):
        """Total variation of the heading along a polyline: degrees turned per cm."""
        seg = np.diff(line, axis=0)
        L = np.hypot(seg[:, 0], seg[:, 1])
        seg, L = seg[L > 1e-6], L[L > 1e-6]
        if len(seg) < 2:
            return 0.0
        hd = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
        return float(np.degrees(np.abs(np.diff(hd)).sum()) / max(L.sum(), 1e-6))

    def _robust_fit(self, pts):
        """Degree-2 curve x(s), y(s) in the distance s along the dashes, fitted with the
        Huber loss (IRLS). Sampled every 1 cm over the dashes only: no extrapolation."""
        s_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        if s_[-1] < 1e-6:
            return pts, 0.0
        deg = 2 if len(pts) >= 4 else 1
        w = np.ones(len(pts))
        for _ in range(5):
            coef = [np.polyfit(s_, pts[:, k], deg, w=np.sqrt(w)) for k in range(2)]
            r = np.hypot(*(np.column_stack([np.polyval(c, s_) for c in coef]) - pts).T)
            w = np.where(r <= self.fit_huber, 1.0, self.fit_huber / np.maximum(r, 1e-9))
        u = np.linspace(0.0, s_[-1], max(int(s_[-1]) + 1, 2))
        fit = np.column_stack([np.polyval(c, u) for c in coef])
        kappa = 0.0
        if deg == 2:                                    # |x'y'' - y'x''| / (x'^2 + y'^2)^1.5
            d1 = [np.polyval(np.polyder(c), u) for c in coef]
            d2 = [np.polyval(np.polyder(c, 2), u) for c in coef]
            kappa = float(np.max(np.abs(d1[0] * d2[1] - d1[1] * d2[0]) /
                                 np.maximum(d1[0] ** 2 + d1[1] ** 2, 1e-9) ** 1.5))
        return fit, kappa

    def _sane_line(self, path):
        """The dashed line if it passes the perception checks (else None, and the reason
        in self.rejected): not folded, a smooth curve no sharper than the car can drive,
        and not jumped from the last frame's line. Returns the fitted curve when
        fit_for_control, else the dashes."""
        self.rejected = None
        if self.fold_max is not None and len(path) >= 3 and self._turn_density(path) > self.fold_max:
            self.rejected = "folded"
            return None
        if self.fit_huber is None:
            return path
        fit, kappa = self._robust_fit(path)
        if self.kappa_max is not None and kappa > self.kappa_max:
            self.rejected = "too_curved"
            return None
        if (self.max_shift is not None and self._prev_fit is not None
                and self._fit_age <= self.shift_max_age):
            prev = self._to_car(self._prev_fit)         # moved with the car since then
            # Only the part near the car: a jump to another line moves all of it, while a
            # corner that has just come into view only bends away further on.
            near = fit if self.shift_near is None else fit[:max(2, int(self.shift_near) + 1)]
            off, alongside = self._side_distance(near, prev)
            if alongside.any() and np.percentile(np.abs(off[alongside]), 90) > self.max_shift:
                self.rejected = "jumped"
                return None
        self.fit, self._prev_fit, self._fit_age = fit, self._to_odo(fit), 0.0   # ground-fixed
        return fit if self.fit_for_control else path

    def _check_topology(self):
        """left limit < dashed line < right limit on every scanline across the lane: a limit
        with too many points on the wrong side of the line (or folded) is dropped."""
        if self.topology_max_wrong is None or self.path is None or len(self.path) < 2:
            return
        for side, sign in (("left", -1.0), ("right", 1.0)):
            line = self.limits[side]
            if line is None or len(line) < 2:
                continue
            off, alongside = self._side_distance(line, self.path)
            wrong = (off * sign <= 0) & alongside
            folded = self.fold_max is not None and len(line) >= 3 and self._turn_density(line) > self.fold_max
            if folded or (alongside.any() and wrong.sum() > self.topology_max_wrong * alongside.sum()):
                self.limits[side] = None

    @property
    def _tracking(self):
        """The line was seen within the last second: look for it only near the car's axis.
        At the start, or lost longer, the whole view (a car put down at an angle)."""
        return self.since_dashes <= 1.0

    def _within_side(self, right, limit, wide):
        """|right| <= limit, but up to `wide` cm on the side the car is turning to hard (the
        smoothed wheel more than turn_wide_min from straight): in a sharp corner the line
        goes far to that side. The other side stays narrow (floor, other loops)."""
        ok = np.abs(right) <= limit
        if wide is not None and self._wheel_s is not None and abs(self._wheel_s - 50) > self.turn_wide_min:
            side = 1.0 if self._wheel_s > 50 else -1.0
            ok |= (right * side > 0) & (np.abs(right) <= wide)
        return ok

    def _where_the_line_can_be(self, dashes, frame):
        """Only the dashes that can be the middle line: not far to the side (other loops of
        the track, the floor beyond it), and on the pink mat (not marks on the floor)."""
        areas = getattr(self, "dash_areas", None)
        if areas is None or len(areas) != len(dashes):
            areas = np.full(len(dashes), np.inf)
        keep = np.ones(len(dashes), bool)
        if len(dashes) and self.dash_max_right is not None and self._tracking:
            keep &= self._within_side(dashes[:, 1], self.dash_max_right, self.turn_wide_dash)
        if len(dashes) and self.mat_hsv is not None and frame is not None and frame.ndim == 3:
            on = self._mat_mask(frame)
            rows = np.clip(((self.far - dashes[:, 0]) * self.s).astype(int), 0, on.shape[0] - 1)
            cols = np.clip(((dashes[:, 1] + self.span) * self.s).astype(int), 0, on.shape[1] - 1)
            keep &= on[rows, cols]
        self.dash_areas = areas[keep]
        if self.dash_lengths is not None and len(self.dash_lengths) == len(keep):
            self.dash_lengths = self.dash_lengths[keep]
        return dashes[keep]

    def _mat_mask(self, frame):
        """Bird's-eye mask of the mat, with the lines on it filled in."""
        hsv = cv2.cvtColor(self._even_view(frame) if self.light_filter else frame, cv2.COLOR_BGR2HSV)
        hues, s_min, v_min = self.mat_hsv
        hue = np.zeros(hsv.shape[:2], bool)
        for lo, hi in hues:
            hue |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
        pink = (hue & (hsv[..., 1] >= s_min) & (hsv[..., 2] >= v_min)).astype(np.uint8) * 255
        bev = pink if self.light_filter else cv2.warpPerspective(
            pink, self.M, self.bev_size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        r = int(round(self.mat_fill_cm * self.s))       # a dash is ~1 cm wide: close over it
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.morphologyEx(bev, cv2.MORPH_CLOSE, disk) > 0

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
        self._frame = frame
        self.held = None
        self._mem_age += self.dt
        self._sent.append((self.dt, *self.last_cmd))
        if self.blind_turn is not None:
            self.turn_meter.push(frame)
        found, wrong_way, turned = self._observe(frame)
        kf = self.p_max is not None
        if kf:                                          # the line moves as the car drives
            v, yaw = self._car_motion()
            self.kf.predict(v, yaw, self.dt, lost=not found)
        if self.uturn is not None or (found and wrong_way):
            wheel, speed = self._turn_around(found, wrong_way)
        elif found:
            if not self.state.startswith("FOLLOW"):     # just re-found the line
                if self.lost_time > self.hold_s:        # lost for long: start the filter afresh
                    self.angle_f = self.kappa_f = None
                if kf and self.blend_s > 0 and self.state != "TURNING AROUND":
                    self._blend = [self.wheel, 0.0]     # from the held wheel, smoothly
                self.resume()
            self._set_reason(None)
            self._valid_run += 1
            if kf and (z := measure_line(self.path)) is not None and self._kf_usable(z):
                low = self.path_dashes is not None and len(self.path_dashes) <= 2
                self.kf.update(z, self.kf_r_low_conf if low else 1.0)
            elif kf:                                    # seen, but too steep to measure: the
                self.kf.seen()                          # car is not lost, so not less sure
            wheel, speed = self._follow()
        elif (center := self._trusted_limits()) is not None:   # dashes missing for a moment
            self.path = center
            if kf and (z := measure_line(center)) is not None and self._kf_usable(z):
                self.kf.update(z, self.kf_r_limits)
            wheel, speed = self._follow("FOLLOW LIMITS")
        elif kf and not self.search_enabled:
            wheel, speed = self._hold_state()
        else:
            wheel, speed = self._search(turned)
        self.wheel, self.speed = wheel, speed
        self.last_cmd = (wheel, speed)
        return wheel, speed

    def _car_motion(self):
        """Speed (cm/s) and yaw rate (deg/s, + = right) of the command sent last frame."""
        p, (wheel, speed) = self.car, self.last_cmd
        steer = math.radians((wheel - 50) / 50 * p.max_steer_deg)
        v = 0.0 if speed < p.speed_deadband else \
            (speed - p.speed_deadband) / (100 - p.speed_deadband) * p.max_speed_cms
        return v, math.degrees(v / p.wheelbase_cm * math.tan(steer))

    def _track_cover(self):
        """Share of the view near the car (track_near cm) that is the pink mat."""
        if self._frame is None or self.mat_hsv is None or self._frame.ndim != 3:
            return 1.0
        if not hasattr(self, "_near_view"):
            fwd = self.far - (np.arange(self.bev_size[1]) + 0.5) / self.s
            self._near_view = (fwd < self.track_near)[:, None] & self.visible
        return float(self._mat_mask(self._frame)[self._near_view].mean())

    def _set_reason(self, reason):
        if reason != self.reason and self.log_events:
            print(f"[lane] {self.state if reason else 'FOLLOW'}: {reason or 'line found'}"
                  + (f" (trace P {self.kf.trace:.0f})" if reason else ""))
        self.reason = reason

    def _hold_state(self):
        """The line is not seen: keep driving along the Kalman filter's held line, and stop
        only when it has become too unsure (trace(P) > p_max for p_max_frames frames) or the
        car is off the mat (less than tau_track of the view near the car is pink)."""
        if self.state != "LOST":                        # just lost: the turn it was making
            self._hold_wheel = self.wheel if self._wheel_s is None else self._wheel_s
            peak = self._peak_turn() if self.hold_peak_turn else None
            if (peak is not None and (peak - 50) * (self._hold_wheel - 50) > 0 and
                    abs(peak - 50) > abs(self._hold_wheel - 50)):
                self._hold_wheel = peak                 # the hardest turn of the last 0.3 s:
                # in a sharp corner the line leaves the view while the turn still tightens
            if self._valid_run >= (self.reacq_frames or 1):   # it was really found before
                self._new_blind_turn()
        self.lost_time += self.dt
        self._blend = None
        self._valid_run = 0
        self._recovering = self.reacq_frames is not None
        self._p_over = self._p_over + 1 if self.kf.trace > self.p_max else 0
        off = self.tau_track is not None and self._track_cover() < self.tau_track
        unsure = self._p_over >= self.p_max_frames
        blind = self._blind_turn_on() and unsure and not off and self.kf.x is not None
        if off or (unsure and not blind) or self.kf.x is None:
            self._blind_over = True
            self.state = "LOST - STOPPED"
            self.target = None
            self._set_reason("off_track" if off else "high_uncertainty")
            return self.wheel, 0.0
        # Not stopped: no dashed line in view at all, or a line that failed the checks.
        lost = self.lost_time
        self.state = "LOST"
        self._set_reason("low_conf" if self.path_dashes is not None else "no_center")
        line = self.kf.line(self.lookahead)
        self.held = line if self._held_line_sane(line) else None
        if self.hold_decay is not None:
            # Keep the turn it was making (smoothed), slowly back toward straight: the car
            # is usually lost in the middle of a curve, and a guess of where the line is
            # can be far off (a line seen almost across the car).
            fade = max(0.0, lost - self.hold_keep)      # kept as it is for hold_keep s
            goal = 50.0 + (self._hold_wheel - 50.0) * math.exp(-fade / self.hold_decay)
            if blind:                                   # finish the turn, not straighten
                goal = self._hold_wheel
            step = self.wheel_rate * self.dt
            if self.delta_u_max is not None:
                step = min(step, self.delta_u_max)
            self.wheel = float(np.clip(goal, self.wheel - step, self.wheel + step))
            self.target = None
            return self.wheel, self.min_speed               # v_min while lost
        self.path = line
        wheel, speed = self._follow("LOST")
        self.path = None        # a guess: not a reference for finding the line next frame
        self.lost_time = lost
        return wheel, min(speed, self.search_speed)

    def _blind_turn_on(self):
        """Lost in a real turn: may the car finish it blind? Limited by how far it has
        really turned (seen in the room, TurnMeter), not by time: with a weak battery the car
        turned at half the speed, and the time limit stopped it in the middle of the U-turn
        (races 2026-12-23 22:29, 23:13, 23:14). Call once per lost frame."""
        if self.blind_turn is None:
            return False
        turned = self.turn_meter.turned()
        self._blind_unseen = self._blind_unseen + 1 if turned is None else 0
        self.blind_deg += turned or 0.0
        self._blind_s += self.dt
        turn = self._hold_wheel - 50.0
        return (not self._blind_over and abs(turn) > self.turn_wide_min and self._blind_unseen <= 5
                and self.blind_turn_min_rate * self._blind_s
                <= math.copysign(1.0, turn) * self.blind_deg < self.blind_turn
                and self._blind_s < self.blind_turn_max_s)

    def _kf_usable(self, z):
        """A line seen almost across the car: where it crosses the station is a long
        extension of it, not a measurement (it put the line 24 cm off, race 2026-12-22)."""
        return self.kf_max_heading is None or abs(z[1]) <= self.kf_max_heading

    def _held_line_sane(self, line):
        """The held line is drawn only while it stays in the camera's view."""
        if self.kf_max_heading is not None and abs(self.kf.x[1]) > self.kf_max_heading:
            return False
        return bool(np.all((line[:, 0] >= self.near - 1) & (line[:, 0] <= self.far + 1) &
                           (np.abs(line[:, 1]) <= self.span)))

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
            peak = self._peak_turn() if self.lost_time > 0.1 else None   # not for one missed frame
            if peak is not None:                        # to the hardest recent turn, smoothly
                step = self.wheel_rate * self.dt
                self.wheel = float(np.clip(peak, self.wheel - step, self.wheel + step))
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

    def _trusted_limits(self):
        """Lane center from the limits, unless it points far from where the car is steering
        (one limit taken for the other, or a line beyond the mat)."""
        center = self.center_from_limits()
        if center is None or self.angle_f is None or not math.isfinite(self.limits_max_dev):
            return center
        fwd, right = self._lookahead_point(center)
        if abs(math.degrees(math.atan2(right, max(fwd, 1e-6))) - self.angle_f) > self.limits_max_dev:
            return None
        return center

    def _lookahead_point(self, pts):
        dist = np.hypot(pts[:, 0], pts[:, 1])
        k = int(np.argmax(dist >= self.lookahead)) if np.any(dist >= self.lookahead) else -1
        if k > 0:                                       # interpolate between two dashes
            a, b = pts[k - 1], pts[k]
            da, db = dist[k - 1], dist[k]
            t = (self.lookahead - da) / max(db - da, 1e-6)
            fwd, right = a + np.clip(t, 0, 1) * (b - a)
        else:
            fwd, right = pts[k]
        return float(fwd), float(right)

    def _calm_on_straights(self, pts, fwd, right, state):
        """On a straight, aim from where the car will be when the commands already sent have
        worked (straight_delay s), not from where the picture shows it. Otherwise each turn
        back to the line is steered twice, and the car zigzags (race 2026-12-24 22:36: +-20 %
        wheel every 1.2 s). Only on a clearly straight line seen far ahead; as soon as it
        bends anywhere in view, the aim is the usual one, so corners are driven as before."""
        now = 0.0
        if state == "FOLLOW" and len(pts) >= 2 and np.hypot(*pts[-1]) >= self.straight_reach:
            line, _ = self._resample(pts, 3.0)
            if len(line) >= 4:
                h = np.degrees(np.unwrap(np.arctan2(*np.diff(line, axis=0).T[::-1])))
                lo, hi = self.straight_bend
                now = float(np.clip((hi - np.ptp(h)) / (hi - lo), 0.0, 1.0))
        # Not in or just out of a corner: the wheel was near straight for the last ~0.3 s.
        lo, hi = self.straight_wheel_max
        used = max((abs(w - self.straight_wheel) for _, w, _ in list(self._sent)[-6:]), default=0.0)
        now *= float(np.clip((hi - used) / (hi - lo), 0.0, 1.0))
        # Off at once, on over ~0.15 s: the car must be settled on the straight.
        self.straightness = min(now, self.straightness + self.dt / 0.15)
        if self.straightness <= 0.0:
            return fwd, right
        turn, ahead, left = 0.0, 0.0, self.straight_delay
        for dt, wheel, speed in reversed(self._sent):
            step = min(dt, left)
            if speed > 0:
                turn += self.straight_yaw_gain * (wheel - self.straight_wheel) * step
                ahead += self.straight_cms * step
            left -= step
            if left <= 0:
                break
        a = math.radians(turn)
        x, y = ahead * math.cos(a / 2), ahead * math.sin(a / 2)
        d = pts - (x, y)
        c, s = math.cos(a), math.sin(a)
        f, r = self._lookahead_point(np.column_stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c]))
        k = self.straightness
        return fwd + k * (f - fwd), right + k * (r * self.straight_gain - right)

    def _remembered(self, pts):
        """Line memory for sharp corners: the line seen reaching well past the look-ahead
        is remembered (odometry frame). While the camera sees only a short piece of it, for
        up to line_memory_s, the piece is continued with the remembered line beyond it, if
        the two agree (the piece ends within line_memory_tol of it). In a sharp corner the
        line bends away ~35 cm ahead and then leaves the narrow view as the car gets close
        (races 2026-12-23 19:48, 20:01): steering by the short piece alone went
        straight on. Returns the line to aim along, or None to use pts as they are."""
        if self.line_memory is None or pts is None or len(pts) < 2:
            return None
        dist = np.hypot(pts[:, 0], pts[:, 1])
        if dist.max() >= self.lookahead + self.line_memory_reach:   # seen far: remember it
            self._mem, self._mem_age = self._to_odo(pts), 0.0
            return None
        if self._mem is None or self._mem_age > self.line_memory or dist.max() >= self.lookahead + 3:
            return None
        mem = self._to_car(self._mem)
        gap = np.hypot(*(mem - pts[-1]).T)
        k = int(np.argmin(gap))
        if gap[k] > self.line_memory_tol:
            return None                                 # not the same line any more
        beyond = mem[k + 1:]
        beyond = beyond[np.hypot(beyond[:, 0], beyond[:, 1]) > dist[-1]]
        if not len(beyond):
            return None
        return np.vstack([pts, beyond])

    def _extended(self, pts):
        """A line that ends before the look-ahead, continued straight along its last
        stretch (the last ~5 cm) until it reaches it. In a sharp corner only 2-3 dashes of
        the line are seen, ending ~18 cm ahead; their last dash is almost straight ahead
        while the line runs off to the side, so aiming at it straightened the wheel in the
        middle of the turn (race 2026-12-23 19:48: 77 -> 52 %, then lost and off the mat)."""
        if len(pts) < 2:
            return pts
        dist = np.hypot(pts[:, 0], pts[:, 1])
        if np.any(dist >= self.lookahead):
            return pts
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        k = int(np.searchsorted(along, along[-1] - 5.0, side="right")) - 1
        d = pts[-1] - pts[max(0, min(k, len(pts) - 2))]
        n = math.hypot(*d)
        if n < 1e-6 or d[0] < 0:                        # no direction, or it runs back
            return pts
        u = d / n
        # |p + t u| = lookahead: t = -p.u + sqrt((p.u)^2 - |p|^2 + L^2)
        p = pts[-1]
        pu = float(p @ u)
        t = -pu + math.sqrt(max(pu * pu - float(p @ p) + self.lookahead ** 2, 0.0))
        return np.vstack([pts, p + t * u])

    def _peak_turn(self):
        """The most-turned wheel of the last `hold_peak` s of following: on the side the
        wheel is turned now, or on either side if it is nearly straight (None if off)."""
        if self.hold_peak is None or not self._recent:
            return None
        wheels = [w for _, w in self._recent]
        if abs(self.wheel - 50) >= 5:                   # turning: only that side counts
            wheels = [w for w in wheels if (w - 50) * (self.wheel - 50) > 0]
        peak = max(wheels, key=lambda w: abs(w - 50)) if wheels else None
        return peak if peak is not None and abs(peak - 50) >= 5 else None

    def _pursuit_angle(self, fwd, right, state):
        """Pure pursuit: the curvature of the arc from the car through the look-ahead point,
        kappa = 2 sin(alpha) / L (1/cm, + = right). Low-passed (EMA, kappa_tau_s); one frame
        may change it at most kappa_jump (an outlier, not a corner). Returned as the target
        angle that arc has at the nominal look-ahead, so the steering gain kp is unchanged."""
        # A near point must not over-steer; a far one (the chain starts beyond the
        # look-ahead) must not under-steer.
        L = float(np.clip(math.hypot(fwd, right), self.pursuit_min_l, self.pursuit_max_l))
        self.kappa = 2.0 * math.sin(math.atan2(right, max(fwd, 1e-6))) / L
        jump = self.limits_kappa_jump if state == "FOLLOW LIMITS" else self.kappa_jump
        if self.kappa_f is None:
            self.kappa_f = self.kappa
        else:
            a = 1.0 - math.exp(-self.dt / self.kappa_tau) if self.kappa_tau > 0 else 1.0
            self.kappa_f += a * float(np.clip(self.kappa - self.kappa_f, -jump, jump))
        self.angle_f = math.degrees(math.asin(float(np.clip(self.kappa_f * self.lookahead / 2, -1, 1))))
        return self.angle_f

    def _filter_angle(self, angle, jump):
        """Low-pass the target angle; one frame may move it at most `jump` deg."""
        if self.angle_f is None:
            self.angle_f = angle
        else:
            a = 1.0 - math.exp(-self.dt / self.target_tau) if self.target_tau > 0 else 1.0
            self.angle_f += a * float(np.clip(angle - self.angle_f, -jump, jump))
        return self.angle_f

    def _follow(self, state="FOLLOW"):
        self.state = state
        self.lost_time = 0.0
        # Target: the point on the dash chain `lookahead` cm from the car.
        pts = self.path
        aim = self._remembered(pts) if state == "FOLLOW" else None
        if aim is None:
            aim = self._extended(pts) if self.extend_short_line else pts
        fwd, right = self._lookahead_point(aim)
        if self.straight_delay is not None:
            fwd, right = self._calm_on_straights(pts, fwd, right, state)
        self.target = (fwd, right)
        raw = math.degrees(math.atan2(right, max(fwd, 1e-6)))     # + = target to the right
        if self.kappa_tau is None:
            angle = self._filter_angle(raw, self.limits_jump if state == "FOLLOW LIMITS" else self.target_jump)
        else:
            angle = self._pursuit_angle(fwd, right, state)
        d_angle = 0.0 if self.prev_angle is None else (angle - self.prev_angle) / self.dt
        if self.d_tau > 0:                              # a noisy target must not kick the wheel
            self.d_angle_f += (1.0 - math.exp(-self.dt / self.d_tau)) * (d_angle - self.d_angle_f)
            d_angle = self.d_angle_f
        self.prev_angle = angle
        wheel = float(np.clip(50 + self.kp * angle + self.kd * d_angle, 0, 100))
        step = self.wheel_rate * self.dt                # the wheel may move this much per frame
        if self.delta_u_max is not None:                # slew-rate clamp: |u_t - u_t-1| <= max
            step = min(step, self.delta_u_max)
        self.wheel = float(np.clip(wheel, self.wheel - step, self.wheel + step))
        if self._blend is not None:                     # re-found: blend from the held wheel
            self._blend[1] += self.dt
            b = min(1.0, self._blend[1] / self.blend_s)
            self.wheel = self._blend[0] + b * (self.wheel - self._blend[0])
            if b >= 1.0:
                self._blend = None
        if self.hold_peak is not None:
            self._clock += self.dt
            self._recent.append((self._clock, self.wheel))
            while self._recent and self._clock - self._recent[0][0] > self.hold_peak:
                self._recent.popleft()

        # Slow down for a large target angle or a sharp turn along the dash chain.
        turn = 0.0
        if len(pts) >= 3:
            seg = np.diff(pts, axis=0)
            hd = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
            turn = abs(hd[-1] - hd[0])
        if self.k_kappa is not None and self.kappa_f is not None:   # v = v_max / (1 + k |kappa|)
            speed = self.max_speed / (1.0 + self.k_kappa * abs(self.kappa_f))
        else:
            slow = min(1.0, max(abs(angle) / self.slow_angle, turn / self.slow_turn))
            speed = float(self.max_speed - (self.max_speed - self.min_speed) * slow)
        if self.speed > 0 and math.isfinite(self.speed_rate):   # no speed jumps while driving
            step = self.speed_rate * self.dt
            speed = float(np.clip(speed, self.speed - step, self.speed + step))
        self.speed = float(np.clip(speed, self.min_speed, self.max_speed))
        if self._recovering:                            # just re-found: v_min until it has
            if state == "FOLLOW" and self._valid_run >= self.reacq_frames:   # been seen on
                self._recovering = False                # reacq_frames frames in a row
            else:
                self.speed = min(self.speed, self.min_speed)
        if state in ("FOLLOW", "FOLLOW LIMITS"):
            a = 1.0 - math.exp(-self.dt / self.hold_smooth) if self.hold_smooth > 0 else 1.0
            self._wheel_s = self.wheel if self._wheel_s is None else self._wheel_s + a * (self.wheel - self._wheel_s)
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
            dots = self.path_dashes if self.path_dashes is not None and self.state == "FOLLOW" else self.path
            for p in self._ground_to_image(dots) * scale:
                cv2.circle(img, (int(p[0]), int(p[1])), max(2, int(2 * scale)), YELLOW, -1)
        if self.held is not None:                       # the Kalman filter's held line
            pts = self._ground_to_image(self.held) * scale
            cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, ORANGE,
                          max(2, int(3 * scale)), cv2.LINE_AA, 4)
        if self.target is not None and self.target[0] > self.near:   # in view only
            tx, ty = self._ground_to_image([self.target])[0] * scale
            color = YELLOW if self.state.startswith("FOLLOW") else ORANGE
            if -1000 < tx < 10000 and -1000 < ty < 10000:
                cv2.circle(img, (int(tx), int(ty)), max(3, int(5 * scale)), color, 2, cv2.LINE_AA)
        if self.state != "FOLLOW":
            label = self.state if self.reason is None else f"{self.state}: {self.reason}"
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
