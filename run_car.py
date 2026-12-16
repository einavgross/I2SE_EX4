"""Watch the real car's camera and drive it by hand.

    python run_car.py           # start any time; it finds the car once the Wi-Fi is connected
    python run_car.py --demo    # no car needed: drive a pretend car (the simulator)
    python run_car.py --check   # only test the connection and camera; never moves the car

Controls (the car keeps its speed when the keys are released):
  UP / DOWN      raise / lower the speed. DOWN stops at 0; press it again for reverse
  LEFT / RIGHT   steer (springs back to center)
  1 .. 9, 0      speed limit 10 % .. 90 %, 100 % (starts at 30 %)
  , / .          steering trim left / right, if the car does not drive straight
  SPACE          emergency stop on/off (the speed goes back to 0)
  ESC            quit (stops the car)
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from car import CarLink, protocol
from car.link import COMMAND_TIMEOUT
from run_sim import ManualDriver, draw_bar, to_surface

UI_FPS = 50
SPEED_RATE = 40.0       # speed %/s while UP/DOWN is held
BAR_H = 84              # height of the panel below the video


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


def run_window(link, limit):
    import pygame as pg

    pg.init()
    screen = pg.display.set_mode((960, 540 + BAR_H), pg.RESIZABLE)
    pg.display.set_caption("Amazing Race - RC car")
    font, big = pg.font.SysFont("consolas", 16), pg.font.SysFont("consolas", 24, bold=True)
    clock = pg.time.Clock()
    steering = ManualDriver()           # only its self-centering wheel is used
    throttle = Throttle()
    trim, estop, had_video = 0, False, False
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
            elif pg.K_0 <= ev.key <= pg.K_9:
                limit = 10 * (ev.key - pg.K_0) or 100
            elif ev.scancode == pg.KSCAN_COMMA:     # scancode: works in any keyboard language
                trim = max(-60, trim - 2)
            elif ev.scancode == pg.KSCAN_PERIOD:
                trim = min(60, trim + 2)

        keys = pg.key.get_pressed()
        active = pg.key.get_focused() and not estop     # window not in front -> car stops
        wheel, _ = steering.update(active and keys[pg.K_LEFT], active and keys[pg.K_RIGHT], 0, 0, dt)
        # The speed is kept, so drop it to 0 when nobody is in control: e-stop, another window in
        # front, picture just lost, or this window was frozen (the link has already stopped the car).
        has_video = link.has_video
        if not active or (had_video and not has_video) or dt > COMMAND_TIMEOUT:
            throttle.stop()
            speed = 0.0
        else:
            speed = throttle.update(keys[pg.K_UP], keys[pg.K_DOWN], limit, dt)
        had_video = has_video
        link.drive(wheel, speed, trim)

        # ---- draw
        W, H = screen.get_size()
        area_h = max(H - BAR_H, 1)
        frame, number = link.latest()
        screen.fill((22, 22, 26))
        if frame is not None:
            if view_key != (number, W, H):              # convert each camera frame only once
                h, w = frame.shape[:2]
                k = min(W / w, area_h / h)
                size = max(int(w * k), 1), max(int(h * k), 1)
                view, view_key = to_surface(pg, cv2.resize(frame, size)), (number, W, H)
            screen.blit(view, ((W - view.get_width()) // 2, (area_h - view.get_height()) // 2))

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
        info = font.render(f"limit {limit}%  trim {trim:+d}", True, (235, 235, 235))
        screen.blit(info, (W - 12 - info.get_width(), y + 28))
        screen.blit(font.render("UP/DOWN speed (kept)   LEFT/RIGHT steer   1-9,0 limit   , . trim   SPACE e-stop   ESC quit",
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
    ap.add_argument("--limit", type=int, default=30, help="starting speed limit %% (default 30)")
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
        return run_check(link) if args.check else run_window(link, args.limit)
    finally:
        link.close()
        if fake:
            fake.close()


if __name__ == "__main__":
    sys.exit(main())
