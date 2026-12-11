"""Drive the FPV RC car simulator.

    python run_sim.py                     # manual driving (keyboard / mouse)
    python run_sim.py --track oval        # another track map (sim/tracks/oval.json)
    python run_sim.py --auto              # start in autonomous mode (lane follower)
    python run_sim.py --auto --speed 60   # autonomous at 60 % (default 30 %)
    python run_sim.py --headless --seconds 60   # autonomous, no window, prints the score
    python run_sim.py --record            # save original/overlay video + CSV to runs/

Manual controls:
  LEFT / RIGHT   steer (wheel springs back to center when released)
  UP / DOWN      raise / lower speed (speed is kept, like cruise control)
  0 .. 9         speed preset 0 % .. 90 %
  mouse          click or drag the Wheel / Speed bars
  C center wheel   SPACE emergency stop   G guide on/off (display-only tracks)   T clear trail
  TAB autonomous on/off   R reset   ESC / Q quit
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from controller import LaneFollower, draw_controls
from sim import RCSim


def open_video_writer(path, fps, size):
    """MP4 writer. H.264 ('avc1') plays everywhere (VS Code, browsers, Windows);
    'mp4v' is the fallback when this OpenCV build has no H.264 encoder."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Cannot write video {path}: no H.264 or mp4v encoder in OpenCV")


class Recorder:
    """Saves runs/<date_time>/original.mp4, overlay.mp4 and commands.csv (SRS FR-18..21)."""

    def __init__(self, fps, size, root=Path(__file__).resolve().parent / "runs"):
        self.dir = Path(root) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.orig = open_video_writer(self.dir / "original.mp4", fps, size)
        self.over = open_video_writer(self.dir / "overlay.mp4", fps, size)
        self.csv_file = open(self.dir / "commands.csv", "w", newline="")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(["time", "frame", "wheel", "speed"])

    def write(self, frame, overlay, t, idx, wheel, speed):
        self.orig.write(frame)
        self.over.write(overlay)
        self.csv.writerow([f"{t:.3f}", idx, f"{wheel:.1f}", f"{speed:.1f}"])

    def close(self):
        self.orig.release()
        self.over.release()
        self.csv_file.close()
        print(f"Recording saved to {self.dir}")


class ManualDriver:
    """Human driving like an RC transmitter: self-centering wheel, sticky throttle."""

    STEER_RATE = 250.0     # wheel %/s while an arrow is held
    CENTER_RATE = 300.0    # wheel %/s back to 50 after release
    SPEED_RATE = 60.0      # speed %/s while UP/DOWN is held

    def __init__(self):
        self.reset()

    def reset(self):
        self.wheel, self.speed = 50.0, 0.0
        self.spring = True     # False after the wheel was set with the mouse

    def update(self, left, right, up, down, dt):
        steer = right - left
        if steer:
            self.spring = True
            self.wheel += steer * self.STEER_RATE * dt
        elif self.spring:
            step = self.CENTER_RATE * dt
            self.wheel = 50.0 if abs(self.wheel - 50) <= step else self.wheel - np.sign(self.wheel - 50) * step
        self.speed += (up - down) * self.SPEED_RATE * dt
        self.wheel = float(np.clip(self.wheel, 0, 100))
        self.speed = float(np.clip(self.speed, 0, 100))
        return self.wheel, self.speed


def summary(info):
    times = ", ".join(f"{t:.2f}s" for t in info["lap_times"])
    return (f"time {info['time']:.1f}s | laps {info['laps']} [{times}] | "
            f"off-track events {info['off_track_events']}")


def run_headless(sim, ctl, seconds, rec):
    frame = sim.reset()
    t0 = time.perf_counter()
    info = sim.info()
    for _ in range(int(seconds * sim.fps)):
        wheel, speed = ctl(frame)
        if rec:
            overlay = ctl.annotate(frame.copy())        # yellow lane center + Wheel/Speed
            rec.write(frame, overlay, info["time"], info["frame"], wheel, speed)
        frame, info = sim.step(wheel, speed)
    wall = time.perf_counter() - t0
    print(summary(info))
    print(f"simulated {seconds}s in {wall:.1f}s ({seconds * sim.fps / wall:.0f} frames/s)")


# ------------------------------------------------------------------------ window
def to_surface(pg, bgr):
    rgb = np.ascontiguousarray(bgr[:, :, ::-1].swapaxes(0, 1))
    return pg.surfarray.make_surface(rgb)


def draw_bar(pg, screen, font, rect, label, value, center_mark=False):
    x, y, w, h = rect
    pg.draw.rect(screen, (55, 55, 62), rect, border_radius=4)
    if center_mark:                              # wheel: fill from the middle
        mid = x + w // 2
        fx = x + int(w * value / 100)
        pg.draw.rect(screen, (90, 170, 250), (min(mid, fx), y, abs(fx - mid) + 2, h))
        pg.draw.line(screen, (200, 200, 200), (mid, y - 2), (mid, y + h + 1))
    else:
        pg.draw.rect(screen, (90, 210, 120), (x, y, int(w * value / 100), h), border_radius=4)
    pg.draw.rect(screen, (150, 150, 160), rect, 1, border_radius=4)
    screen.blit(font.render(f"{label}: {value:5.1f}%", True, (235, 235, 235)), (x + 6, y + 3))


def run_window(sim, ctl, auto, rec, scale):
    import pygame as pg

    pg.init()
    cam = sim.camera.p
    fpv_w, fpv_h = cam.width * scale, cam.height * scale
    side_w = 360
    W, H = fpv_w + side_w, max(fpv_h + 80, 560)
    screen = pg.display.set_mode((W, H))
    pg.display.set_caption("Amazing Race - RC car FPV simulator")
    font = pg.font.SysFont("consolas", 16)
    small = pg.font.SysFont("consolas", 14)
    clock = pg.time.Clock()

    driver = ManualDriver()
    frame = sim.reset()
    info = sim.info()
    estop, guide = False, True
    on_mat = sim.track.cfg["center_line_on_mat"]    # then G has nothing to toggle
    # Fit the minimap into the side panel, so tall track maps don't push the bars off-screen.
    max_mini_h = H - 260                          # room left for the bars and status lines
    mini_w = side_w
    mini_h = sim.render_topdown(mini_w).shape[0]
    if mini_h > max_mini_h:
        mini_w = int(side_w * max_mini_h / mini_h)
        mini_h = sim.render_topdown(mini_w).shape[0]
    mini_x = fpv_w + (side_w - mini_w) // 2
    wheel_bar = (fpv_w + 12, mini_h + 10, side_w - 24, 22)
    speed_bar = (fpv_w + 12, mini_h + 40, side_w - 24, 22)

    def bar_value(rect, mx):
        return float(np.clip((mx - rect[0]) / rect[2] * 100, 0, 100))

    running = True
    while running:
        dt = 1.0 / sim.fps
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                running = False
            elif ev.type == pg.KEYDOWN:
                k = ev.key
                if k in (pg.K_ESCAPE, pg.K_q):
                    running = False
                elif k == pg.K_TAB:
                    auto = not auto
                    if auto:
                        ctl.resume()                # keeps the memory of where the line was
                    else:                           # manual takes over at the current command
                        driver.wheel, driver.speed = ctl.wheel, ctl.speed
                    driver.spring = True
                elif k == pg.K_SPACE:
                    estop = not estop
                    driver.speed = 0.0
                elif k == pg.K_g:
                    guide = not guide
                elif k == pg.K_t:
                    sim.trail = sim.trail[-1:]
                elif k == pg.K_c:
                    driver.wheel, driver.spring = 50.0, True
                elif k == pg.K_r:
                    frame = sim.reset(); ctl.reset(); driver.reset(); info = sim.info()
                elif pg.K_0 <= k <= pg.K_9:
                    driver.speed = 10.0 * (k - pg.K_0)
            if ev.type in (pg.MOUSEBUTTONDOWN, pg.MOUSEMOTION) and pg.mouse.get_pressed()[0]:
                mx, my = pg.mouse.get_pos()
                for rect, attr in ((wheel_bar, "wheel"), (speed_bar, "speed")):
                    x, y, w, h = rect
                    if x <= mx <= x + w and y - 4 <= my <= y + h + 4:
                        setattr(driver, attr, bar_value(rect, mx))
                        if attr == "wheel":
                            driver.spring = False

        keys = pg.key.get_pressed()
        driver.update(keys[pg.K_LEFT], keys[pg.K_RIGHT], keys[pg.K_UP], keys[pg.K_DOWN], dt)
        if estop:
            driver.speed = 0.0                      # no hidden speed build-up during e-stop
        if auto:
            wheel, speed = ctl(frame)
        else:
            ctl.see(frame)                          # remember the line while driving by hand
            wheel, speed = driver.wheel, driver.speed
        if estop:
            speed = 0.0
        ctl.commanded(wheel, speed)                 # dead reckoning uses what was really sent

        def overlay(img):
            """Autonomous: yellow computed lane center. Always: the Wheel/Speed sent."""
            if auto:
                ctl.annotate(img, draw_text=False)
            draw_controls(img, wheel, speed)
            return img

        view = sim.view(guide)                      # (display-only guide, if not on mat)
        big = overlay(cv2.resize(view, (fpv_w, fpv_h), interpolation=cv2.INTER_LINEAR))
        if rec:                                     # recording: clean frame + overlay
            rec.write(frame, overlay(frame.copy()), info["time"], info["frame"], wheel, speed)
        frame, info = sim.step(wheel, speed)

        # ---- draw
        screen.fill((22, 22, 26))
        screen.blit(to_surface(pg, big), (0, 0))
        screen.blit(to_surface(pg, sim.render_topdown(mini_w, guide=guide)), (mini_x, 0))
        draw_bar(pg, screen, font, wheel_bar, "Wheel", wheel, center_mark=True)
        draw_bar(pg, screen, font, speed_bar, "Speed", speed)

        mode = "MANUAL"
        if auto:
            mode = "AUTONOMOUS" + ("" if ctl.state == "FOLLOW" else f" - {ctl.state}")
        lines = [
            (f"mode: {mode}" + ("  [E-STOP]" if estop else ""), (255, 200, 80) if estop else (235, 235, 235)),
            (f"track: {sim.track.name}   time: {info['time']:6.1f} s", None),
            (f"laps: {info['laps']}   last lap: " +
             (f"{info['lap_times'][-1]:.2f} s" if info["lap_times"] else "-"), None),
            (f"off-track events: {info['off_track_events']}" + ("   << OFF TRACK" if info["off_track"] else ""),
             (255, 90, 90) if info["off_track"] else None),
            (f"lane offset: {info['lateral_offset_cm'] + 0.0:+5.1f} cm", None),   # + 0.0 avoids "-0.0"
            (f"velocity: {info['velocity_cms']:5.1f} cm/s   fps: {clock.get_fps():4.1f}", None),
            (("middle line: on mat" if on_mat else f"guide: {'on' if guide else 'off'}")
             + f"   rec: {'on' if rec else 'off'}", None),
        ]
        y = speed_bar[1] + 34
        for text, color in lines:
            screen.blit(font.render(text, True, color or (220, 220, 220)), (fpv_w + 12, y))
            y += 20
        help_lines = [
            "LEFT/RIGHT steer   UP/DOWN speed   0-9 speed preset   mouse: drag the bars",
            "C center   SPACE e-stop   G guide   T clear trail   TAB autonomous   R reset   ESC quit",
        ]
        for i, t in enumerate(help_lines):
            screen.blit(small.render(t, True, (170, 170, 180)), (12, fpv_h + 14 + i * 22))
        pg.display.flip()
        clock.tick(sim.fps)                         # real-time pacing

    pg.quit()
    print(summary(info))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="default", help="track name in sim/tracks/ or path to a .json map")
    ap.add_argument("--auto", action="store_true", help="start in autonomous mode (TAB toggles)")
    ap.add_argument("--speed", type=float, default=30,
                    help="autonomous speed %% (default 30; above 45 it slows to 45 in curves)")
    ap.add_argument("--headless", action="store_true", help="autonomous, no window, as fast as possible")
    ap.add_argument("--seconds", type=float, default=60, help="race length for --headless")
    ap.add_argument("--record", action="store_true", help="save videos + CSV to runs/")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--scale", type=int, default=2, help="FPV window zoom")
    args = ap.parse_args()
    if args.fps <= 0 or args.scale <= 0 or args.seconds <= 0:
        ap.error("--fps, --scale and --seconds must be positive")
    if not 0 < args.speed <= 100:
        ap.error("--speed must be between 0 and 100")

    sim = RCSim(args.track, fps=args.fps)
    cam = sim.camera.p
    ctl = LaneFollower(cam, fps=args.fps, max_speed=args.speed, min_speed=min(args.speed, 45.0))
    rec = Recorder(args.fps, (cam.width, cam.height)) if args.record else None
    try:
        if args.headless:
            run_headless(sim, ctl, args.seconds, rec)
        else:
            run_window(sim, ctl, args.auto, rec, args.scale)
    finally:
        if rec:
            rec.close()


if __name__ == "__main__":
    main()
