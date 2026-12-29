"""Watch the real car's camera and drive it: by hand, or autonomously along the lane.

    python run_car.py           # start any time; it finds the car once the Wi-Fi is connected
    python run_car.py --demo    # no car needed: drive a pretend car (the simulator)
    python run_car.py --check   # only test the connection and camera; never moves the car

The lane follower (controller/lane_follower.py) runs on every camera frame. It draws
the dashed middle line it follows (yellow) and the left (blue) and right (red) limits.

Every race (autonomous mode on, until it ends) is saved to races/<date_time>/:
    original.mp4   the camera video
    overlay.mp4    the same with the lane lines and the Wheel % / Speed % sent
    commands.csv   time, frame, wheel, speed - one row per camera frame
    laps.csv       lap, lap_time, total_time - if laps were driven
The race time runs from TAB (or, driving by hand, from the first move) until the race
ends; it is shown top right with the laps, also in overlay.mp4. Laps are counted by
themselves: one each time the car is back where the race began.
(not in --demo, which is not the real car)

Controls (the car keeps its speed when the keys are released):
  TAB            autonomous on/off: follow the dashed middle line at the speed limit.
                 Any arrow key takes back control.
  UP / DOWN      raise / lower the speed. DOWN stops at 0; press it again for reverse
  LEFT / RIGHT   steer (springs back to center)
  1 .. 9, 0      speed limit 10 % .. 90 %, 100 % (starts at 20 %), also the autonomous speed
  , / .          steering trim left / right, if the car does not drive straight
  L              lap by hand, and from now on laps are counted from this place
  BACKSPACE      race time and laps back to 0
  F              light filter on/off: evens out uneven light, shadows and glare before the
                 lane is looked for (starts on; --no-filter starts it off). The recorded
                 original.mp4 is never filtered: compare on it with compare_filter.py
  SPACE          emergency stop on/off (the speed goes back to 0)
  ESC            quit (stops the car)
"""
import argparse
import csv
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from car import CarLink, protocol
from car.link import COMMAND_TIMEOUT
from controller import LaneFollower, draw_controls
from controller.lap_counter import LapCounter
from controller.tuning import CONTROL, PERCEPTION, RECOVERY, STATE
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
#  - no memory / searching: it relies on dead reckoning from the commands, which is wrong
#    for the real car (it caused phantom U-turns at full lock). Line lost -> stop.
#  - the wheel turns at most 300 %/s, so one bad frame cannot swing it lock to lock.
# Smoother steering (races of 2026-12-16 20:44 and 2026-12-20; no extra lag in turns):
#  - the target angle may move at most 8 deg per frame (4 while following the limits): a
#    misread dash or limit is absorbed, a real curve passes through;
#  - a limits target more than 15 deg from where the car steers is not trusted (it was
#    often the other limit, swinging the wheel lock to lock);
#  - the derivative term is low-passed (0.1 s): it amplified dash noise;
#  - speed changes at most 20 %/s; the line lost in a tight turn: keep turning for 0.8 s,
#    with the hardest turn of the last 0.3 s on that side (race 2026-12-21 14:46: damaged
#    video swung the wheel from 12 to 33 just before the line was lost: it went straight on);
#  - a dash chain that comes back toward the car (> 1 cm) is not the lane line: in that
#    race the damaged picture's block edges made such chains;
# Where the dashed line can be (race 2026-12-21 20:36: in a turn it followed two pieces of
# the outer limit seen across the car, and drove off the mat; then lines on the floor):
#  - the first dash within 18 cm of the car's axis, none further than 25 cm to the side;
#  - dashes only on the pink mat;
#  - a line of only 2 small dashes (< 1.6 cm^2: the pieces of the limit were ~1) may not
#    run more than 60 deg across the car's heading (they ran at 76-90 deg).
MAT_HSV = (((140, 179), (0, 8)), 50, 60)   # pink/red hue ranges (OpenCV 0..179), min S, min V
LIVE_CAMERA = dict(CAMERA, pitch_deg=-1.5)
LIVE_CONTROLLER = dict(CONTROLLER, far_cm=50.0, start_max_cm=35.0, link_cm=(1.5, 12.0), min_dashes=2,
                       lane_width_cm=18.0, wheel_rate=300.0, search=False,
                       target_jump_deg=8.0, limits_jump_deg=4.0, limits_max_dev_deg=15.0,
                       d_tau_s=0.1, speed_rate=20.0, hold_s=0.8, hold_peak_s=0.3,
                       fan_back_cm=1.0, start_max_right_cm=18.0, dash_max_right_cm=25.0,
                       mat_hsv=MAT_HSV, cross_max_deg=60.0,
                       **PERCEPTION, **CONTROL, **STATE, **RECOVERY)   # controller/tuning.py
CURVE_SPEED = 0.8       # autonomous: speed in sharp curves, as a part of the speed limit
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
    moves; a lap is counted by LapCounter, or by hand with L."""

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
        t = max(0.0, now - self.mark)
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


def set_video_fps(path, written, real):
    """Make an MP4 written at `written` frames/s play at `real` frames/s, without encoding it
    again: only its clock rate (the timescale of the mvhd and mdhd boxes) is changed. Every
    frame stays, one per row of commands.csv. A file that is not as expected is left alone."""
    def boxes(data, start, end):
        while start + 8 <= end:
            size, kind, head = int.from_bytes(data[start:start + 4], "big"), data[start + 4:start + 8], 8
            if size == 1:
                size, head = int.from_bytes(data[start + 8:start + 16], "big"), 16
            size = size or end - start
            if size < head:
                return
            yield kind, start + head, min(start + size, end)
            start += size

    def patch(data, start, end):
        found = 0
        for kind, a, b in boxes(data, start, end):
            if kind in (b"trak", b"mdia"):
                found += patch(data, a, b)
            elif kind in (b"mvhd", b"mdhd"):            # version, flags, 2 dates, timescale
                at = a + (20 if data[a] == 1 else 12)
                scale = int.from_bytes(data[at:at + 4], "big") * real / written
                data[at:at + 4] = max(1, round(scale)).to_bytes(4, "big")
                found += 1
        return found

    try:
        with open(path, "r+b") as f:
            f.seek(0, 2)
            end, pos = f.tell(), 0
            while pos + 8 <= end:                       # find moov without reading the video
                f.seek(pos)
                head = f.read(16)
                size = int.from_bytes(head[:4], "big")
                size = int.from_bytes(head[8:16], "big") if size == 1 else size or end - pos
                if head[4:8] == b"moov":
                    f.seek(pos)
                    data = bytearray(f.read(size))
                    if patch(data, 8, len(data)) >= 2:
                        f.seek(pos)
                        f.write(data)
                        return True
                    return False
                if size < 8:
                    return False
                pos += size
    except OSError as e:
        print(f"Video speed of {path} not corrected: {e}")
    return False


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
        self._first = self._last = 0.0                  # time of the first / last frame
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._write, daemon=True)
        self._thread.start()

    def add(self, t, frame, overlay, wheel, speed):
        if (frame.shape[1], frame.shape[0]) != self.size:  # the camera changed size mid-race
            frame, overlay = cv2.resize(frame, self.size), cv2.resize(overlay, self.size)
        self._queue.put((t, self.frames, frame, overlay, wheel, speed))
        self._first, self._last = (t if self.frames == 0 else self._first), t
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
        # The camera delivers fewer frames than its nominal rate: play them as fast as they
        # really came, or the video (and the clock drawn in it) runs too fast.
        if self.frames > 1 and self._last > self._first:
            fps = (self.frames - 1) / (self._last - self._first)
            for name in ("original.mp4", "overlay.mp4"):
                set_video_fps(self.dir / name, self.fps, fps)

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


def real_lane_follower(width, height, fps):
    """Real car: the live camera and the track, as measured above."""
    camera = CameraParams(**{**LIVE_CAMERA, "width": width, "height": height})
    return LaneFollower(camera, fps=fps, **LIVE_CONTROLLER)


def demo_lane_follower(width, height, fps):
    """Pretend car: the simulator's camera, sent at a larger size."""
    return LaneFollower(CameraParams(width=width, height=height), fps=fps)


class Autopilot:
    """Runs the lane follower once per new camera frame."""

    def __init__(self, make_follower, races_dir=None):
        self.make, self.races_dir = make_follower, races_dir
        self.ctl, self.size, self.number, self.time = None, None, None, None
        self.wheel, self.speed = 50.0, 0.0
        self.race, self.race_start = None, None     # recording of the current race
        self.timer = LapTimer()                       # race time and laps
        self.lap_counter = LapCounter()               # counts them by itself
        self.light_filter = None                      # None: as the lane follower's settings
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
                if self.light_filter is None:
                    self.light_filter = self.ctl.light_filter
                self.ctl.light_filter = self.light_filter
            elif self.time is not None:                 # the real time between frames
                self.ctl.dt = min(max(now - self.time, 0.01), 0.2)
            self.number, self.time = number, now
            ctl = self.ctl
            ctl.max_speed, ctl.min_speed = limit, CURVE_SPEED * limit
            if auto:
                self.wheel, speed = ctl(frame)
                self.speed = min(speed, limit)          # searching too: never above the limit
                self._count_laps(frame, self.speed, now, pushed=ctl.blind_turn is not None)
                self._record(frame, now)
            else:
                ctl.see(frame)
                ctl.commanded(manual[0], max(0.0, manual[1]))
                self._count_laps(frame, max(0.0, manual[1]), now, pushed=False)
        return (self.wheel, self.speed) if auto else manual

    def _count_laps(self, frame, speed, now, pushed):
        """A lap when the car is back where the race began (controller/lap_counter.py).
        pushed: the follower has already shown this frame to its turn meter."""
        meter = self.ctl.turn_meter
        if not pushed:
            meter.push(frame)
        if not self.timer.running:
            return
        at = self.lap_counter.update(meter.now, meter.turned(), speed, self.ctl.dt, now)
        if at is not None and (t := self.timer.lap(at)) is not None:
            print(f"Lap {len(self.timer.laps)}: {fmt_time(t)}")

    def lap(self, now):
        """Key L: a lap by hand; the start line is here from now on."""
        t = self.timer.lap(now)
        if t is None:
            self.lap_counter.reset()                    # it only started the clock
        else:
            self.lap_counter.here(now)
        return t

    def set_light_filter(self, on):
        """The light filter on or off, at once and for a lane follower made later."""
        self.light_filter = on
        if self.ctl:
            self.ctl.light_filter = on

    def reset_timer(self):
        self.timer.reset()
        self.lap_counter.reset()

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
            if (at := self.lap_counter.finish()) is not None:       # done just before the end
                self.timer.lap(at)
            self.timer.stop(time.monotonic())
            self.in_race = False
        if self.race:
            self.race.close(self.timer.laps)
            self.race = None

    def start(self):
        self.end_race()                 # a new TAB is a new race
        self.reset_timer()              # ...with its own time and laps
        self.timer.go(time.monotonic())
        self.in_race = True
        if self.ctl:
            self.ctl.resume()           # keeps the memory of where the line was
            self.ctl.wheel = 50.0       # the wheel rate limit starts from straight
        self.wheel, self.speed = 50.0, 0.0

    @property
    def state(self):
        return self.ctl.state if self.ctl else "waiting for video"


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


def run_window(link, limit, make_follower=real_lane_follower, races_dir=RACES_DIR, light_filter=None):
    import pygame as pg

    pg.init()
    screen = pg.display.set_mode((960, 540 + BAR_H), pg.RESIZABLE)
    pg.display.set_caption("Amazing Race - RC car")
    font, big = pg.font.SysFont("consolas", 16), pg.font.SysFont("consolas", 24, bold=True)
    clock = pg.time.Clock()
    steering = ManualDriver()           # only its self-centering wheel is used
    throttle = Throttle()
    pilot = Autopilot(make_follower, races_dir)
    pilot.light_filter = light_filter
    try:
        _window_loop(pg, screen, font, big, clock, link, limit, pilot, steering, throttle)
    finally:
        pilot.end_race()                # quitting mid-race still saves it


def _window_loop(pg, screen, font, big, clock, link, limit, pilot, steering, throttle):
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
                t = pilot.lap(time.monotonic())
                if t is not None:
                    print(f"Lap {len(pilot.timer.laps)}: {fmt_time(t)}")
            elif ev.key == pg.K_BACKSPACE:              # time and laps back to zero
                pilot.reset_timer()
            elif ev.key == pg.K_f or ev.scancode == pg.KSCAN_F:   # any keyboard language
                pilot.set_light_filter(not pilot.light_filter)
                print(f"Light filter {'on' if pilot.light_filter else 'off'}")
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
                small = cv2.resize(frame, size)
                if pilot.ctl and pilot.number == number:    # lane lines found in this frame
                    pilot.ctl.annotate(small, draw_text=False)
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
        light = "on" if pilot.light_filter else "off"
        info = font.render(f"{mode}   limit {limit}%  trim {trim:+d}  filter {light}", True,
                           (255, 220, 60) if auto else (235, 235, 235))
        screen.blit(info, (W - 12 - info.get_width(), y + 28))
        screen.blit(font.render("TAB auto  UP/DN speed  LT/RT steer  1-0 limit  , . trim  "
                                "L lap  BKSP reset time  SPACE stop  ESC quit",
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
    ap.add_argument("--no-filter", action="store_true", help="start with the light filter off (key F switches it)")
    args = ap.parse_args()
    if not 0 < args.limit <= 100:
        ap.error("--limit must be between 1 and 100")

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
            return run_window(link, args.limit, demo_lane_follower, races_dir=None)
        return run_window(link, args.limit, light_filter=False if args.no_filter else None)
    finally:
        link.close()
        if fake:
            fake.close()


if __name__ == "__main__":
    sys.exit(main())
