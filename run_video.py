"""Run the lane follower on a recorded FPV video from the RC car: draw the lane center and
the required controls (Wheel % and Speed %).

    python run_video.py vids/7.mp4              # process, show a preview window, save results
    python run_video.py vids/7.mp4 --no-show    # process without a window (faster)

For every frame it finds the dashed middle line, draws it (yellow), and computes the
required controls: what our controller would send to the car in this situation. It is the
controller that drives the real car (run_car.py), at the same speed limit.
Saved to runs/<video>_<date_time>/:
    original.mp4   the input video (copied)
    overlay_<n>.mp4  yellow followed line + required Wheel % / Speed % on every frame
                     (<n> = the original's name, e.g. overlay_7.mp4 for 7.mp4)
    commands.csv   time, frame, wheel, speed - one row per original video frame
                   (the required controls, as on the overlay)
    measured.csv   the same columns: what the car in the video really did, measured from
                   the moving floor (visual odometry, see controller/ego_motion.py)

Somebody else drove the car in the video, so it does not react to our controls: when that
driver is beside the line, the required Wheel keeps pointing back to it. The controller is
told how the car really moved.

Keys in the preview window: SPACE pause, ESC / Q stop (results so far are saved).
"""
import argparse
import csv
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2

from controller import LaneFollower, draw_controls
from controller.ego_motion import EgoMotion
from run_sim import open_video_writer
from sim.camera import CameraParams

# ---------------------------------------------------------------------------------------
# Calibration of the real car's FPV camera (from vids/7.mp4, 848 x 478 @ 25 fps).
# The two lane edges of a straight section meet at image row ~232 (horizon), which gives
# the tilt. The field of view is a typical wide FPV lens; the camera height sets the
# scale in cm (the lane then measures ~18 cm). Adjust these after measuring the car.
CAMERA = dict(width=848, height=478, hfov_deg=120.0, height_cm=6.0, pitch_deg=1.6,
              forward_cm=6.0, blur=0, noise_std=0)

# Controller settings for the real (hand-drawn) track: dashes ~3.4 cm apart (measured),
# so dashes are linked only 1.5-7 cm apart and with at most 40 deg turn; the camera is
# so low that dashes beyond ~40 cm are too blurred to separate.
# These are the base: LIVE_CONTROLLER in run_car.py builds on them and is what is used.
CONTROLLER = dict(far_cm=40.0, link_cm=(1.5, 7.0), link_max_turn_deg=40.0, start_max_cm=25.0,
                  lookahead_cm=22.0, dash_len_cm=(0.8, 8.0), dash_area_cm2=(0.3, 10.0),
                  lane_width_cm=15.0)

SPEED_LIMIT = 20.0      # %, the speed limit of our races
# ---------------------------------------------------------------------------------------


def make_camera(width, height):
    return CameraParams(**{**CAMERA, "width": width, "height": height})


def make_controller(width, height, fps):
    """The real car's controller, with the camera of these videos. The mat may have any
    light colour (the course videos show a white one), so the pink mat is not checked."""
    from run_car import CURVE_SPEED, LIVE_CONTROLLER        # here: run_car imports this file
    settings = {**LIVE_CONTROLLER, "mat_hsv": None, "tau_track": None, "log_events": False}
    return LaneFollower(make_camera(width, height), fps=fps, max_speed=SPEED_LIMIT,
                        min_speed=CURVE_SPEED * SPEED_LIMIT, **settings)


def process(video, out_root="runs", show=True):
    video = Path(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = Path(out_root) / f"{video.stem}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(video, out / f"original{video.suffix}")
    overlay_path = out / f"overlay_{video.stem}.mp4"           # e.g. overlay_7.mp4
    writer = open_video_writer(overlay_path, fps, (w, h))   # H.264: plays everywhere
    csv_file = open(out / "commands.csv", "w", newline="")
    log = csv.writer(csv_file)
    log.writerow(["time", "frame", "wheel", "speed"])
    measured_file = open(out / "measured.csv", "w", newline="")
    measured_log = csv.writer(measured_file)
    measured_log.writerow(["time", "frame", "wheel", "speed"])

    ctl = make_controller(w, h, fps)
    ego = EgoMotion(make_camera(w, h), fps=fps)    # measures what the car is doing
    found = idx = 0
    next_show = time.perf_counter()
    t0 = time.perf_counter()
    paused = False
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                wheel, speed = ctl(frame)               # the required controls
                ego.update(frame)
                measured = ego.wheel_percent(), ego.speed_percent()
                ctl.commanded(*measured)                # the car did this, not what we ask
                found += ctl.state.startswith("FOLLOW")
                overlay = ctl.annotate(frame.copy(), draw_text=False)
                draw_controls(overlay, wheel, speed)
                writer.write(overlay)
                log.writerow([f"{idx / fps:.3f}", idx, f"{wheel:.1f}", f"{speed:.1f}"])
                measured_log.writerow([f"{idx / fps:.3f}", idx, *(f"{m:.1f}" for m in measured)])
                idx += 1
            if show:                                    # preview at the video's real speed
                cv2.imshow("FPV video - lane follower (SPACE pause, ESC quit)", overlay)
                next_show += 1.0 / fps
                wait = int((next_show - time.perf_counter()) * 1000)
                key = cv2.waitKey(max(1, wait) if not paused else 30) & 0xFF
                if paused:
                    next_show = time.perf_counter()
                if key in (27, ord("q")):
                    break
                if key == ord(" "):
                    paused = not paused
            elif idx % 100 == 0:
                print(f"  frame {idx}/{total}", end="\r")
    finally:
        cap.release()
        writer.release()
        csv_file.close()
        measured_file.close()
        if show:
            cv2.destroyAllWindows()

    wall = time.perf_counter() - t0
    print(f"{video.name}: {idx} frames @ {fps:.2f} fps | lane center found in "
          f"{found / max(idx, 1):.0%} of frames | {idx / wall:.0f} frames/s")
    print(f"Saved to {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="FPV video file, e.g. vids/7.mp4")
    ap.add_argument("--no-show", action="store_true", help="no preview window")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "runs"),
                    help="output folder (default: runs/)")
    args = ap.parse_args()
    process(args.video, args.out, show=not args.no_show)


if __name__ == "__main__":
    main()
