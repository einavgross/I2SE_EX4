"""Compare the lane follower with and without the light filter on a recorded video.

    python compare_filter.py                          # the last race in races/
    python compare_filter.py 2026-12-27_17-45-36      # a race by its name
    python compare_filter.py vids/7.mp4               # any video from the car's camera
    python compare_filter.py --seconds 20 --show      # only 20 s, and watch it while it works

Saved to runs/compare_filter_<name>_<date_time>.mp4, at the speed it was driven:
    left    without the filter        right   with the filter
    top     the camera picture with the lines found (yellow: the line followed)
    bottom  what the lane is looked for in: the ground from above, as it is / evened out,
            with a green dot on every dash found
At the end it prints how often each one followed the line, and how evenly the mat was lit.

The video stays as recorded: steering differently does not move the car differently. In a race
both get the wheel the car was really sent, so they are compared on the same picture.
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from run_car import CURVE_SPEED, real_lane_follower
from run_sim import open_video_writer

ROOT = Path(__file__).resolve().parent
SIZE = (640, 360)                       # of each camera picture


def find_video(name):
    """(video file, its commands.csv rows or None, short name)."""
    if name is None:
        races = sorted(p.parent for p in (ROOT / "races").glob("*/original.mp4"))
        if not races:
            raise SystemExit("no races in races/: give a video file")
        name = races[-1].name
    race = ROOT / "races" / name
    if (race / "original.mp4").exists():
        return race / "original.mp4", list(csv.DictReader(open(race / "commands.csv"))), name
    if Path(name).is_file():
        return Path(name), None, Path(name).stem
    raise SystemExit(f"{name}: no such race or video")


def unevenness(ctl, view):
    """Brightness of the mat: (bright 5 % - dark 5 %) / middle. 0 = the same everywhere."""
    mat = ctl._light._mat(view) & ctl.visible
    light = view.max(axis=2)[mat]
    light = light[light > 60]                           # not the black lines
    if light.size < 0.1 * ctl.visible.sum():
        return np.nan
    lo, mid, hi = np.percentile(light, (5, 50, 95))
    return (hi - lo) / mid


def panel(ctl, frame, title):
    """Camera picture with the lines found, over the top-down view with the dashes found."""
    top = ctl.annotate(cv2.resize(frame, SIZE), draw_text=False)
    view = ctl._even_view(frame) if ctl.light_filter else ctl._warp(frame, (255, 255, 255))
    uneven = unevenness(ctl, view)
    low = view.copy()
    low[~ctl.visible] = 40
    k = SIZE[0] / low.shape[1]
    low = cv2.resize(low, (SIZE[0], int(low.shape[0] * k)), interpolation=cv2.INTER_LINEAR)
    for fwd, right in ctl.dashes:
        at = ((right + ctl.span) * ctl.s * k, (ctl.far - fwd) * ctl.s * k)
        cv2.circle(low, tuple(int(v) for v in at), 6, (0, 200, 0), 2, cv2.LINE_AA)
    img = np.vstack([top, low])
    text = f"{title}   wheel {ctl.wheel:3.0f} %   {ctl.state}"
    img[:32] = img[:32] // 4                            # a dark band behind the text
    cv2.putText(img, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img[:img.shape[0] // 2 * 2], uneven


def compare(name=None, seconds=None, show=False, video=True, out=ROOT / "runs"):
    path, rows, label = find_video(name)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    times = [float(r["time"]) for r in rows] if rows else None
    if times and times[-1] > 0:
        fps = max(len(times) - 1, 1) / times[-1]        # as fast as it was really driven
    ctls, writer, file = None, None, None
    frames, followed, uneven, differ = 0, [0, 0], [[], []], 0
    while True:
        ok, frame = cap.read()
        t = times[frames] if times and frames < len(times) else frames / fps
        if not ok or (seconds and t > seconds) or (times and frames >= len(times)):
            break
        if ctls is None:
            ctls = [real_lane_follower(frame.shape[1], frame.shape[0], fps) for _ in range(2)]
            for ctl, on in zip(ctls, (False, True)):
                ctl.light_filter, ctl.log_events = on, False
        wheels = []
        for ctl in ctls:
            if frames and times:
                ctl.dt = min(max(t - times[frames - 1], 0.01), 0.2)
            ctl.max_speed, ctl.min_speed = 20, 20 * CURVE_SPEED
            wheels.append(ctl(frame)[0])
        panels = [panel(c, frame, n) for c, n in zip(ctls, ("WITHOUT filter", "WITH filter"))]
        for k, ctl in enumerate(ctls):
            followed[k] += ctl.state == "FOLLOW"
            uneven[k].append(panels[k][1])
            if rows:                                    # both go on from what was really sent
                ctl.wheel = float(rows[frames]["wheel"])
                ctl.last_cmd = (ctl.wheel, float(rows[frames]["speed"]))
        differ += abs(wheels[0] - wheels[1]) > 5
        frames += 1
        if video or show:
            img = np.hstack([p for p, _ in panels])
            if video and writer is None:
                out = Path(out)
                out.mkdir(parents=True, exist_ok=True)
                file = out / f"compare_filter_{label}_{datetime.now():%Y-%m-%d_%H-%M-%S}.mp4"
                writer = open_video_writer(file, fps, (img.shape[1], img.shape[0]))
            if writer:
                writer.write(img)
            if show:
                cv2.imshow("without | with light filter (Q: stop)", img)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    if not frames:
        raise SystemExit(f"{path}: no pictures in this video")
    light = [float(np.nanmedian(u)) if np.isfinite(u).any() else float("nan") for u in uneven]
    return dict(name=label, frames=frames, followed=[100 * f / frames for f in followed],
                uneven=light, differ=100 * differ / frames, file=file)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video", nargs="*", help="race names or video files (default: the last race)")
    ap.add_argument("--seconds", type=float, help="only the first seconds")
    ap.add_argument("--show", action="store_true", help="watch it while it works")
    ap.add_argument("--no-video", action="store_true", help="only print the numbers")
    args = ap.parse_args(argv)
    for name in args.video or [None]:
        r = compare(name, args.seconds, args.show, not args.no_video)
        print(f"\n{r['name']}: {r['frames']} pictures          without filter   with filter")
        print(f"  followed the dashed line           {r['followed'][0]:8.1f} %   {r['followed'][1]:8.1f} %")
        print(f"  unevenness of the light on the mat {100 * r['uneven'][0]:8.1f} %   {100 * r['uneven'][1]:8.1f} %")
        print(f"  wheel differs by more than 5 %     in {r['differ']:.1f} % of the pictures")
        if r["file"]:
            print(f"  Saved {r['file']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
