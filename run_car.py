"""Watch the real car's camera and drive it: by hand, or autonomously along the lane.

    python run_car.py           # start any time; it finds the car once the Wi-Fi is connected
    python run_car.py --demo    # no car needed: drive a pretend car (the simulator)
    python run_car.py --check   # only test the connection and camera; never moves the car

The lane follower (controller/lane_follower.py) runs on every camera frame. It draws
the dashed middle line it follows (yellow) and the left (blue) and right (red) limits.
It reads only a region of interest (ROI, boxed in grey; by default the lower 45 % of the
frame, where the track is), but the whole frame is shown and recorded:
    python run_car.py --roi-y 0.6,1.0 --roi-x 0.05,0.95   # rows / columns, fractions
    python run_car.py --debug-roi                         # also show the raw ROI crop
(or the environment variables CAR_ROI_Y, CAR_ROI_X, CAR_DEBUG_ROI=1)

Every race (autonomous mode on, until it ends) is saved to races/<date_time>/:
    original.mp4   the camera video
    overlay.mp4    the same with the lane lines and the Wheel % / Speed % sent
    commands.csv   time, frame, wheel, speed - one row per camera frame
    laps.csv       lap, lap_time, total_time - if laps were counted (L)
The race time runs from TAB (or, driving by hand, from the first move) until the race
ends; it is shown top right with the laps, also in overlay.mp4.
(not in --demo, which is not the real car)

Controls (the car keeps its speed when the keys are released):
  TAB            autonomous on/off: follow the dashed middle line at the speed limit.
                 Any arrow key takes back control.
  UP / DOWN      raise / lower the speed. DOWN stops at 0; press it again for reverse
  LEFT / RIGHT   steer (springs back to center)
  1 .. 9, 0      speed limit 10 % .. 90 %, 100 % (starts at 20 %), also the autonomous speed
  , / .          steering trim left / right, if the car does not drive straight
  L              lap: press as the car crosses the start line (counts laps, lap times)
  BACKSPACE      race time and laps back to 0
  R              raw ROI crop in the corner on/off (for setting the ROI)
  SPACE          emergency stop on/off (the speed goes back to 0)
  ESC            quit (stops the car)
"""
import argparse
import csv
import math
import os
import queue
import sys
import threading
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import cv2

from car import CarLink, protocol
from car.link import COMMAND_TIMEOUT
from controller import LaneFollower, draw_controls
from run_sim import ManualDriver, draw_bar, open_video_writer, to_surface
from run_video import CAMERA, CONTROLLER
from sim.camera import CameraParams

UI_FPS = 50
SPEED_RATE = 40.0       # speed %/s while UP/DOWN is held
BAR_H = 84              # height of the panel below the video

# ---------------------------------------------------------------------------------------
# The live camera and the pink track (measured on the races of 2026-12-16, races/):
#  - tilt: the live picture sits higher than in the recorded videos (horizon at 51 % of the
#    height, not 48.5 %); -1.5 deg makes the two lane limits parallel on straight track.
#  - dashes repeat every 4-8 cm (median 5.5): link them up to 12 cm apart, and follow only
#    2+ linked dashes (a lone dark blob was often noise and swung the wheel).
#  - the lane is ~18 cm wide; the dashes are seen from ~20 to 50 cm ahead.
#  - line lost -> it keeps driving and searches with the camera only: turn toward the side
#    the line was last seen, then drive to a limit line in view, then scan (full lock /
#    straight, by time). No memory / U-turns: those rely on dead reckoning from the
#    commands, which is wrong for the real car (it caused phantom U-turns at full lock).
#    It never gives up; SPACE (e-stop) or an arrow key stops it.
#  - the wheel turns at most 300 %/s, so one bad frame cannot swing it lock to lock.
#  - walls: the solid lines are never crossed. Each frame is scanned from the bottom up for
#    the nearest solid line on each side; every command's arc must stay 1.5 cm from them for
#    25 cm ahead (at ~45 cm/s and 0.25 s delay the car moves ~11 cm before it reacts),
#    otherwise the nearest clear Wheel is sent. Without dashes it follows half a lane in
#    from a wall (FOLLOW WALL) instead of driving to it.
#  - clutter beyond the limits (races of 2026-12-20: chair wheels, shoes, boxes, floor marks,
#    other loops' dashed lines) is ignored: dashes count only on the pink mat (hue 155-175,
#    saturation >= 80 on all race days; the floor and the furniture have almost no colour)
#    and only between the two walls; and the more the wheel is turned, the shorter the
#    window the dashes are taken from (50 cm straight, 32 cm at full lock), because in a
#    turn the camera looks past the outer limit.
#  - smooth turns (races of 2026-12-20, ~20 fps: the Wheel jumped up to 70-78 % in one frame
#    when searching or guarded, was turned past 30 % half of the time, and the speed in
#    those turns was only ~10 % lower than on straights - sharp turns whipped the camera
#    off the track): the Wheel moves at most 8 % per frame in every state (a full swing
#    takes ~0.6 s; 16 % when the guard steers away from a wall), and the real speed drops
#    with the steering / the curve ahead, by 65 % at full lock. Real speed grows with
#    (Speed - ~10 %), so at the 20 % limit a full-lock turn is driven at 13.5 %, never < 12 %.
#    In the simulator at 20 fps this kept the car on track up to a 35 % limit (before: off
#    the track 5 times in 30 s at 35 %), at the same lap times at 20-25 %.
WHEEL_STEP = 8.0        # % per frame
TURN_SLOW = 0.65        # real-speed drop at full lock (0.65 = to 35 %)
SPEED_DEADBAND = 10.0   # %: below this the car does not move
MIN_MOVE_SPEED = 12.0   # %: never slower than this in a turn
MAT_HSV = (((140, 179), (0, 8)), 50, 60)   # pink/red hue ranges (OpenCV 0..179), min S, min V
LIVE_CAMERA = dict(CAMERA, pitch_deg=-1.5)
LIVE_CONTROLLER = dict(CONTROLLER, far_cm=50.0, start_max_cm=35.0, link_cm=(1.5, 12.0), min_dashes=2,
                       lane_width_cm=18.0, wheel_rate=300.0,
                       search=True, dead_reckoning=False, search_timeout_s=math.inf,
                       walls=True, guard_cm=25.0, guard_margin_cm=1.5,
                       mat_hsv=MAT_HSV, turn_far_cm=32.0,
                       wheel_step=WHEEL_STEP, turn_slow=TURN_SLOW, min_move_speed=MIN_MOVE_SPEED,
                       speed_deadband=SPEED_DEADBAND)
CURVE_SPEED = 0.8       # autonomous: speed in sharp curves, as a part of the speed limit
#  - region of interest: the algorithm reads only this part of the frame (fractions of the
#    width / height). The live horizon is at ~51-53 % of the height and the ground window
#    ends 50 cm ahead at ~58 %, so 0.55 keeps the room (desks, people, chairs) out. The
#    window and the race videos still show the whole frame, with the ROI boxed.
#    Change it with --roi-y / --roi-x, or the CAR_ROI_Y / CAR_ROI_X environment variables.
LIVE_ROI = (0.0, 0.55, 1.0, 1.0)        # (x0, y0, x1, y1)
# ---------------------------------------------------------------------------------------
RACES_DIR = Path(__file__).resolve().parent / "races"


def fmt_time(t):
    """83.456 -> '1:23.45'."""
    if t is None:
        return "-"
    m, sec = divmod(max(t, 0.0), 60)
    return f"{int(m)}:{sec:05.2f}"


class LapTimer:
    """Race time and laps. The clock starts with the race (TAB) or when the car first
    moves; a lap is counted with L as the car crosses the start line (the real car has no
    map, so nothing else can tell where a lap ends)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.start, self.end, self.mark = None, None, None
        self.laps = []                  # lap times, s

    def go(self, now):
        """Start the clock (if not running yet)."""
        if self.start is None:
            self.start = self.mark = now
            self.end = None

    def stop(self, now):
        if self.start is not None and self.end is None:
            self.end = now

    def lap(self, now):
        """The car crossed the start line: one more lap. Before the clock runs: starts it."""
        if self.start is None or self.end is not None:
            self.reset()
            self.go(now)
            return None
        t = now - self.mark
        self.laps.append(t)
        self.mark = now
        return t

    @property
    def running(self):
        return self.start is not None and self.end is None

    def elapsed(self, now):
        if self.start is None:
            return 0.0
        return (self.end if self.end is not None else now) - self.start

    def current(self, now):
        """Time of the lap being driven."""
        if self.mark is None:
            return 0.0
        return (self.end if self.end is not None else now) - self.mark

    @property
    def best(self):
        return min(self.laps) if self.laps else None

    @property
    def last(self):
        return self.laps[-1] if self.laps else None

    def lines(self, now):
        """Text for the screen: time / lap count / lap times."""
        return [f"TIME {fmt_time(self.elapsed(now))}",
                f"LAPS {len(self.laps)}   lap {fmt_time(self.current(now))}",
                f"last {fmt_time(self.last)}   best {fmt_time(self.best)}"]

    def draw(self, img, now):
        """Time and laps, top right of a frame (in place; any size)."""
        h, w = img.shape[:2]
        k = max(0.45, w / 1280 * 0.9)
        for i, text in enumerate(self.lines(now)):
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, k, 2)
            org = (w - tw - int(12 * k), int((32 + 30 * i) * k))
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, k, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, k, (60, 230, 255), 2, cv2.LINE_AA)
        return img


class RaceRecorder:
    """Saves one race: original video, overlay video and commands. The files are written
    by a background thread, so the car's control loop never waits for the disk."""

    def __init__(self, root, fps, size):
        name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.dir = Path(root) / name
        n = 2
        while self.dir.exists():                        # two races in the same second
            self.dir, n = Path(root) / f"{name}_{n}", n + 1
        self.dir.mkdir(parents=True)
        self.fps, self.size, self.frames = fps, size, 0
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._write, daemon=True)
        self._thread.start()

    def add(self, t, frame, overlay, wheel, speed):
        if (frame.shape[1], frame.shape[0]) != self.size:  # the camera changed size mid-race
            frame, overlay = cv2.resize(frame, self.size), cv2.resize(overlay, self.size)
        self._queue.put((t, self.frames, frame, overlay, wheel, speed))
        self.frames += 1

    def _write(self):
        # Opening the video writers can take a second: here, not in the control loop.
        original = open_video_writer(self.dir / "original.mp4", self.fps, self.size)
        overlay_video = open_video_writer(self.dir / "overlay.mp4", self.fps, self.size)
        with open(self.dir / "commands.csv", "w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["time", "frame", "wheel", "speed"])
            while (item := self._queue.get()) is not None:
                t, idx, frame, overlay, wheel, speed = item
                original.write(frame)
                overlay_video.write(overlay)
                log.writerow([f"{t:.3f}", idx, f"{wheel:.1f}", f"{speed:.1f}"])
        original.release()
        overlay_video.release()

    def close(self, laps=None):
        """Finish writing (the frames still queued too), and the lap times if any."""
        self._queue.put(None)
        self._thread.join()
        if laps:
            with open(self.dir / "laps.csv", "w", newline="") as f:
                log = csv.writer(f)
                log.writerow(["lap", "lap_time", "total_time"])
                total = 0.0
                for i, t in enumerate(laps, 1):
                    total += t
                    log.writerow([i, f"{t:.2f}", f"{total:.2f}"])
        print(f"Race saved: {self.dir} ({self.frames} frames"
              + (f", {len(laps)} laps, best {fmt_time(min(laps))})" if laps else ")"))


def real_lane_follower(width, height, fps, roi=LIVE_ROI):
    """Real car: the live camera and the track, as measured above."""
    camera = CameraParams(**{**LIVE_CAMERA, "width": width, "height": height})
    ctl = LaneFollower(camera, fps=fps, roi=roi, **LIVE_CONTROLLER)
    for note in ctl.roi_notes:
        print("ROI:", note)
    return ctl


def demo_lane_follower(width, height, fps, roi=(0.0, 0.0, 1.0, 1.0)):
    """Pretend car: the simulator's camera, sent at a larger size."""
    return LaneFollower(CameraParams(width=width, height=height), fps=fps, roi=roi)


def parse_span(text, name):
    """'0.55,1' -> (0.55, 1.0): a start and an end, fractions of the frame."""
    try:
        a, b = (float(v) for v in str(text).replace(" ", "").split(","))
    except ValueError:
        raise ValueError(f"{name} must be START,END (fractions, e.g. 0.55,1.0), got {text!r}")
    if not 0 <= a < b <= 1:
        raise ValueError(f"{name} must have 0 <= START < END <= 1, got {text!r}")
    return a, b


def roi_settings(roi_x=None, roi_y=None, default=LIVE_ROI, env=os.environ):
    """The ROI from the command line, else the environment, else the default."""
    x = roi_x or env.get("CAR_ROI_X")
    y = roi_y or env.get("CAR_ROI_Y")
    x0, x1 = parse_span(x, "ROI x") if x else (default[0], default[2])
    y0, y1 = parse_span(y, "ROI y") if y else (default[1], default[3])
    return x0, y0, x1, y1


class Autopilot:
    """Runs the lane follower once per new camera frame."""

    def __init__(self, make_follower, races_dir=None):
        self.make, self.races_dir = make_follower, races_dir
        self.ctl, self.size, self.number, self.time = None, None, None, None
        self.wheel, self.speed = 50.0, 0.0
        self.race, self.race_start = None, None     # recording of the current race
        self.timer = LapTimer()                       # race time and laps
        self.in_race = False                          # autonomous race running (TAB)

    def update(self, frame, number, auto, limit, manual):
        """New frame: look for the lane. Returns the command for the car: the follower's
        (auto) or the manual one, which the follower is told about (dead reckoning).
        Autonomous frames are recorded as a race; the race ends when auto goes off."""
        if not auto:
            self.end_race()
        if frame is None:
            return (self.wheel, self.speed) if auto else manual
        if number != self.number:
            now = time.monotonic()
            size = frame.shape[1], frame.shape[0]
            if size != self.size:
                self.ctl, self.size = self.make(*size, protocol.VIDEO_FPS), size
            elif self.time is not None:                 # the real time between frames
                self.ctl.dt = min(max(now - self.time, 0.01), 0.2)
            self.number, self.time = number, now
            ctl = self.ctl
            ctl.max_speed, ctl.min_speed = limit, CURVE_SPEED * limit
            if auto:
                self.wheel, speed = ctl(frame)
                self.speed = min(speed, limit)          # searching too: never above the limit
                self._record(frame, now)
            else:
                ctl.see(frame)
                ctl.commanded(manual[0], max(0.0, manual[1]))
        return (self.wheel, self.speed) if auto else manual

    def _record(self, frame, now):
        if self.races_dir is None:
            return
        if self.race is None:
            self.race = RaceRecorder(self.races_dir, protocol.VIDEO_FPS, self.size)
            self.race_start = now
        overlay = self.ctl.annotate(frame.copy(), draw_text=False)
        draw_controls(overlay, self.wheel, self.speed)
        self.timer.draw(overlay, now)
        self.race.add(now - self.race_start, frame, overlay, self.wheel, self.speed)

    def end_race(self):
        if self.in_race:                    # an autonomous race ended: its clock stops
            self.timer.stop(time.monotonic())
            self.in_race = False
        if self.race:
            self.race.close(self.timer.laps)
            self.race = None

    def start(self):
        self.end_race()                 # a new TAB is a new race
        self.timer.reset()              # ...with its own time and laps
        self.timer.go(time.monotonic())
        self.in_race = True
        if self.ctl:
            self.ctl.resume()           # keeps the memory of where the line was
            self.ctl.wheel = 50.0       # the wheel rate limit starts from straight
            self.ctl.last_cmd = (50.0, 0.0)
        self.wheel, self.speed = 50.0, 0.0

    @property
    def state(self):
        if not self.ctl:
            return "waiting for video"
        return self.ctl.state + ("  GUARD" if self.ctl.guarded else "")


class Throttle:
    """Keeps the speed (-100..100 %) until UP/DOWN changes it."""

    def __init__(self):
        self.speed = 0.0
        self._block = 0         # direction that must be released and pressed again at 0

    def update(self, up, down, limit, dt):
        direction = int(up) - int(down)
        if direction != self._block:
            self._block = 0
        if direction and not self._block:
            new = self.speed + direction * SPEED_RATE * dt
            if self.speed * new < 0 or (self.speed and not new):    # braking: stop at 0 first
                new, self._block = 0.0, direction
            self.speed = new
        self.speed = max(-limit, min(limit, self.speed))
        return self.speed

    def stop(self):
        self.speed = 0.0


def run_window(link, limit, make_follower=real_lane_follower, races_dir=RACES_DIR, debug_roi=False):
    import pygame as pg

    pg.init()
    screen = pg.display.set_mode((960, 540 + BAR_H), pg.RESIZABLE)
    pg.display.set_caption("Amazing Race - RC car")
    font, big = pg.font.SysFont("consolas", 16), pg.font.SysFont("consolas", 24, bold=True)
    clock = pg.time.Clock()
    steering = ManualDriver()           # only its self-centering wheel is used
    throttle = Throttle()
    pilot = Autopilot(make_follower, races_dir)
    try:
        _window_loop(pg, screen, font, big, clock, link, limit, pilot, steering, throttle, debug_roi)
    finally:
        pilot.end_race()                # quitting mid-race still saves it


def _window_loop(pg, screen, font, big, clock, link, limit, pilot, steering, throttle, debug_roi=False):
    trim, estop, had_video, auto = 0, False, False, False
    view, view_key = None, None

    while True:
        dt = clock.tick(UI_FPS) / 1000
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                return
            if ev.type != pg.KEYDOWN:
                continue
            if ev.key == pg.K_ESCAPE:
                return
            if ev.key == pg.K_SPACE:
                estop = not estop
            elif ev.key == pg.K_l or ev.scancode == pg.KSCAN_L:   # crossed the start line (any keyboard language)
                t = pilot.timer.lap(time.monotonic())
                if t is not None:
                    print(f"Lap {len(pilot.timer.laps)}: {fmt_time(t)}")
            elif ev.key == pg.K_BACKSPACE:              # time and laps back to zero
                pilot.timer.reset()
            elif ev.key == pg.K_r or ev.scancode == pg.KSCAN_R:   # raw ROI crop inset on/off
                debug_roi = not debug_roi
                view_key = None
            elif ev.key == pg.K_TAB:
                auto = not auto
                if auto:
                    pilot.start()
                else:                                   # manual takes over at the current command
                    steering.wheel, throttle.speed = pilot.wheel, pilot.speed
            elif pg.K_0 <= ev.key <= pg.K_9:
                limit = 10 * (ev.key - pg.K_0) or 100
            elif ev.scancode == pg.KSCAN_COMMA:     # scancode: works in any keyboard language
                trim = max(-60, trim - 2)
            elif ev.scancode == pg.KSCAN_PERIOD:
                trim = min(60, trim + 2)

        keys = pg.key.get_pressed()
        arrows = keys[pg.K_LEFT] or keys[pg.K_RIGHT] or keys[pg.K_UP] or keys[pg.K_DOWN]
        if auto and arrows:                             # take back control
            auto = False
            steering.wheel, throttle.speed = pilot.wheel, pilot.speed
        active = pg.key.get_focused() and not estop     # window not in front -> car stops
        wheel, _ = steering.update(active and keys[pg.K_LEFT], active and keys[pg.K_RIGHT], 0, 0, dt)
        # The speed is kept, so drop it to 0 when nobody is in control: e-stop, another window in
        # front, picture just lost, or this window was frozen (the link has already stopped the car).
        # Autonomous mode ends too: it must not drive on blind or unwatched.
        has_video = link.has_video
        if not active or (had_video and not has_video) or dt > COMMAND_TIMEOUT:
            throttle.stop()
            auto = False
            speed = 0.0
        else:
            speed = throttle.update(keys[pg.K_UP], keys[pg.K_DOWN], limit, dt)
        had_video = has_video
        frame, number = link.latest()
        wheel, speed = pilot.update(frame if has_video else None, number, auto, limit, (wheel, speed))
        if abs(speed) > 0 and pilot.timer.start is None:   # manual driving: the clock starts moving
            pilot.timer.go(time.monotonic())
        link.drive(wheel, speed, trim)

        # ---- draw
        W, H = screen.get_size()
        area_h = max(H - BAR_H, 1)
        screen.fill((22, 22, 26))
        if frame is not None:
            if view_key != (number, W, H):              # convert each camera frame only once
                h, w = frame.shape[:2]
                k = min(W / w, area_h / h)
                size = max(int(w * k), 1), max(int(h * k), 1)
                small = cv2.resize(frame, size)                 # the FULL frame is shown
                if pilot.ctl and pilot.number == number:    # lane lines found in this frame
                    pilot.ctl.annotate(small, draw_text=False)
                elif pilot.ctl:
                    pilot.ctl.draw_roi(small)
                if debug_roi and pilot.ctl:                     # what the algorithm reads, raw
                    raw = pilot.ctl.crop(frame)
                    k = 0.35 * size[0] / raw.shape[1]
                    inset = cv2.resize(raw, (max(int(raw.shape[1] * k), 1), max(int(raw.shape[0] * k), 1)))
                    cv2.rectangle(inset, (0, 0), (inset.shape[1] - 1, inset.shape[0] - 1), (255, 255, 255), 1)
                    cv2.putText(inset, "ROI (raw)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (255, 255, 255), 1, cv2.LINE_AA)
                    ih, iw = inset.shape[:2]
                    if ih < small.shape[0] and iw < small.shape[1]:
                        small[4:4 + ih, small.shape[1] - 4 - iw:small.shape[1] - 4] = inset
                view, view_key = to_surface(pg, small), (number, W, H)
            screen.blit(view, ((W - view.get_width()) // 2, (area_h - view.get_height()) // 2))
            vx = (W + view.get_width()) // 2                 # time and laps: top right of the view
            for i, text in enumerate(pilot.timer.lines(time.monotonic())):
                img = (big if i == 0 else font).render(text, True, (255, 230, 60))
                box = img.get_rect(topright=(vx - 10, 10 + i * 28 + (0 if i == 0 else 6)))
                pg.draw.rect(screen, (22, 22, 26), box.inflate(12, 6), border_radius=4)
                screen.blit(img, box)

        message = None
        if estop:
            message = "E-STOP  (SPACE to release)"
        elif not link.has_video:
            message = "VIDEO LOST" if frame is not None else "Waiting for the car..."
        if message:
            text = big.render(message, True, (255, 110, 90))
            box = text.get_rect(center=(W // 2, area_h // 2))
            pg.draw.rect(screen, (22, 22, 26), box.inflate(24, 16), border_radius=6)
            screen.blit(text, box)

        y = H - BAR_H + 8
        bar_w = (W - 36) // 2
        draw_bar(pg, screen, font, (12, y, bar_w, 22), "Wheel", wheel, center_mark=True)
        draw_bar(pg, screen, font, (24 + bar_w, y, bar_w, 22), "Reverse" if speed < 0 else "Speed", abs(speed))
        color = (90, 210, 120) if link.has_video else (255, 200, 80)
        screen.blit(font.render(link.status(), True, color), (12, y + 28))
        mode = f"AUTONOMOUS - {pilot.state}" if auto else "MANUAL"
        if pilot.race:
            mode = f"REC  {mode}"
        info = font.render(f"{mode}   limit {limit}%  trim {trim:+d}", True,
                           (255, 220, 60) if auto else (235, 235, 235))
        screen.blit(info, (W - 12 - info.get_width(), y + 28))
        screen.blit(font.render("TAB auto  UP/DN speed  LT/RT steer  1-0 limit  , . trim  "
                                "L lap  BKSP reset  R roi  SPACE stop  ESC quit",
                                True, (170, 170, 180)), (12, y + 50))
        pg.display.flip()


def run_check(link, seconds=15):
    """Print what was found. Sends no movement."""
    print(f"Looking for the car at {link.ip} (up to {seconds} s)...")
    last, end, seen = None, time.monotonic() + seconds, None
    while time.monotonic() < end:
        status = link.status()
        if status.split("  ")[0] != last:
            last = status.split("  ")[0]
            print(" ", status)
        if link.has_video and seen is None:
            seen = time.monotonic()
        if seen and time.monotonic() - seen > 3:        # 3 s of video: enough to measure fps
            break
        time.sleep(0.1)
    frame, count = link.latest()
    print(f"  UDP video packets: {link.packets}, incomplete frames: {link.assembler.dropped}")
    if frame is None:
        print("RESULT: no video.")
        return 1
    path = Path(__file__).resolve().parent / "runs" / f"check_{datetime.now():%Y-%m-%d_%H-%M-%S}.png"
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), frame)
    print(f"RESULT: OK - {link.source} {link.codec} {frame.shape[1]}x{frame.shape[0]}, "
          f"{link.fps:.0f} fps, {count} frames. Picture saved to {path}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="drive a pretend car, no hardware needed")
    ap.add_argument("--check", action="store_true", help="test connection and camera, without moving the car")
    ap.add_argument("--ip", default=protocol.CAR_IP, help="the car's address (default %(default)s)")
    ap.add_argument("--limit", type=int, default=20, help="starting speed limit %% (default 20)")
    ap.add_argument("--roi-y", metavar="START,END",
                    help="rows the algorithm reads, fractions of the height "
                         f"(default {LIVE_ROI[1]},{LIVE_ROI[3]}; env CAR_ROI_Y)")
    ap.add_argument("--roi-x", metavar="START,END",
                    help=f"columns it reads, fractions of the width (default {LIVE_ROI[0]},{LIVE_ROI[2]}; env CAR_ROI_X)")
    ap.add_argument("--debug-roi", action="store_true",
                    help="show the raw ROI crop in a corner (R toggles it; env CAR_DEBUG_ROI=1)")
    args = ap.parse_args()
    if not 0 < args.limit <= 100:
        ap.error("--limit must be between 1 and 100")
    try:
        roi = roi_settings(args.roi_x, args.roi_y,
                           default=(0.0, 0.0, 1.0, 1.0) if args.demo else LIVE_ROI)
    except ValueError as e:
        ap.error(str(e))
    debug_roi = args.debug_roi or os.environ.get("CAR_DEBUG_ROI", "") not in ("", "0")
    print(f"ROI (x0, y0, x1, y1): {roi}")

    fake = None
    if args.demo:
        from car.fake import IP, FakeCar
        fake = FakeCar().start()
        link = CarLink(IP, **fake.ports, rtsp=False)
    else:
        link = CarLink(args.ip)
    link.start()
    try:
        if args.check:
            return run_check(link)
        if args.demo:
            return run_window(link, args.limit, partial(demo_lane_follower, roi=roi), races_dir=None,
                              debug_roi=debug_roi)
        return run_window(link, args.limit, partial(real_lane_follower, roi=roi), debug_roi=debug_roi)
    finally:
        link.close()
        if fake:
            fake.close()


if __name__ == "__main__":
    sys.exit(main())
