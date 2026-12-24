"""Simulator benchmark (SRS FR-27): score the real car's lane follower in the simulator.

    python benchmark_sim.py                          # all tracks, 20 and 30 %, 3 starts, 60 s
    python benchmark_sim.py --tracks default corners --speeds 20
    python benchmark_sim.py --set lookahead=26.0     # change a setting (a LaneFollower attribute)
    python benchmark_sim.py --seconds 30 --jobs 4

The controller is the one the real car uses (run_car.real_lane_follower, with every value of
controller/tuning.py), in a simulator made like the real car: low camera (6 cm), pink mat,
18 cm lane, 3 cm dashes, 0.25 s delay, the camera tilt 1 deg off (it is only known to ~1 deg).

Tracks:
    default   sim/tracks/default.json
    oval      sim/tracks/oval.json
    small     the default track at 80 % size (tighter turns)
    corners   a U shape with 90 deg corners both ways, 10 cm radius (the car turns no
              tighter than ~10 cm): the sharpest corners the car can drive

Each run starts on the start line: centered, or 5 cm off at 30 deg (both sides).
Per run: laps, off-track events (the middle of the car more than half a lane from the
center), mean distance from the lane center (cm), and the share of frames the line was
LOST / the car was stopped. A run passes with at least one lap and no off-track event.
Results are printed and saved to runs/benchmark_sim_<date_time>.csv. The exit code is 1 if
a run fails (for use before a race or in CI).

The simulator draws clean dashes, so it does not show everything that goes wrong on the
real mat (missing or blurred dashes in sharp corners): use benchmark_races.py for that.
"""
import argparse
import ast
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TRACKS = ("default", "oval", "small", "corners")
STARTS = ((0.0, 0.0), (5.0, 30.0), (-5.0, -30.0))      # (shift cm to the right, yaw deg)


def corners_centerline(radius=10.0):
    """U shape on a 200 x 150 cm mat, 90 deg corners both ways, rounded with `radius`."""
    poly = [(25, 25), (175, 25), (175, 125), (125, 125), (125, 80), (75, 80), (75, 125), (25, 125)]
    pts = []
    for i in range(len(poly)):
        a, b, c = (np.array(poly[k % len(poly)], float) for k in (i - 1, i, i + 1))
        p0 = b + (a - b) / np.linalg.norm(a - b) * radius
        p1 = b + (c - b) / np.linalg.norm(c - b) * radius
        for t in np.linspace(0, 1, 5):                  # rounded corner (quadratic Bezier)
            pts.append(((1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t ** 2 * p1).tolist())
        end = c + (b - c) / np.linalg.norm(b - c) * radius
        n = int(np.linalg.norm(end - p1) // 20)
        pts += [(p1 + (end - p1) * k / n).tolist() for k in range(1, n)]
    k = 5 + 3                                           # start half way along a straight
    return pts[k:] + pts[:k]


def make_sim(track):
    """The simulator made like the real car (as tests/test_car.py)."""
    from car import protocol as P
    from sim import CarParams, RCSim, Track
    from sim.camera import CameraParams
    from sim.track import TRACKS_DIR
    base = "oval" if track == "oval" else "default"
    cfg = json.load(open(TRACKS_DIR / f"{base}.json"))
    if track == "small":
        c = np.array(cfg["centerline"], float)
        cfg["centerline"] = ((c - c.mean(axis=0)) * 0.8 + c.mean(axis=0)).tolist()
    elif track == "corners":
        cfg["centerline"] = corners_centerline()
    cfg.update(lane_width_cm=18, mat_color=[180, 120, 230], guide_dash_cm=[3, 3])
    camera = CameraParams(width=640, height=360, hfov_deg=120, height_cm=6, pitch_deg=-1.5,
                          forward_cm=6, blur=3, noise_std=3)
    return RCSim(Track(cfg), car=CarParams(max_speed_cms=200, latency_s=0.25), camera=camera,
                 fps=P.VIDEO_FPS)


def parse_settings(items):
    """['name=value', ...] -> {name: value} (values are Python literals: 0.5, None, True)."""
    out = {}
    for item in items or []:
        name, _, value = item.partition("=")
        try:
            out[name] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            raise SystemExit(f"--set {item}: the value must be a number, None, True or False")
    return out


def run_one(job):
    """One run: (track, speed, start, seconds, settings) -> result dict."""
    track, speed, (shift, yaw), seconds, settings = job
    from car import protocol as P
    from run_car import CURVE_SPEED, real_lane_follower
    sim = make_sim(track)
    t = sim.track
    x, y = t.center[0] + shift * t.right[0]
    frame = sim.reset((x, y, math.atan2(t.tangent[0][1], t.tangent[0][0]) + math.radians(yaw)))
    sim.camera.p.pitch_deg = -0.5                       # the real tilt is only known to ~1 deg
    ctl = real_lane_follower(640, 360, P.VIDEO_FPS)
    ctl.log_events = False
    for name, value in settings.items():
        if not hasattr(ctl, name):
            raise SystemExit(f"--set {name}: the lane follower has no setting with this name")
        setattr(ctl, name, value)
    ctl.max_speed, ctl.min_speed = speed, speed * CURVE_SPEED
    frames, lost, stopped, offsets = int(seconds * P.VIDEO_FPS), 0, 0, []
    for _ in range(frames):
        wheel, v = ctl(frame)
        lost += ctl.state.startswith("LOST")
        stopped += ctl.state.endswith("STOPPED")
        frame, info = sim.step(wheel, v)
        offsets.append(abs(info["lateral_offset_cm"]))
    ok = info["laps"] >= 1 and info["off_track_events"] == 0
    return dict(track=track, speed=speed, start=f"{shift:+.0f}cm {yaw:+.0f}deg", laps=info["laps"],
                off_track=info["off_track_events"], center_cm=round(float(np.mean(offsets)), 2),
                lost_pct=round(100 * lost / frames, 1), stopped_pct=round(100 * stopped / frames, 1),
                result="PASS" if ok else "FAIL")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tracks", nargs="+", choices=TRACKS, default=list(TRACKS))
    ap.add_argument("--speeds", nargs="+", type=float, default=[20.0, 30.0], help="speed limits, %%")
    ap.add_argument("--seconds", type=float, default=60.0, help="length of each run (FR-27: 60 s)")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                    help="change a lane follower attribute, e.g. lookahead=26.0 or (newer versions) line_memory=None")
    ap.add_argument("--jobs", type=int, default=None, help="runs in parallel (default: all cores)")
    ap.add_argument("--out", default=str(ROOT / "runs"), help="folder for the CSV")
    args = ap.parse_args(argv)
    settings = parse_settings(args.set)
    jobs = [(tr, sp, st, args.seconds, settings) for tr in args.tracks for sp in args.speeds for st in STARTS]
    print(f"{len(jobs)} runs of {args.seconds:.0f} s" + (f", settings {settings}" if settings else ""))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run_one, jobs))

    cols = ["track", "speed", "start", "laps", "off_track", "center_cm", "lost_pct", "stopped_pct", "result"]
    print(f"\n{'track':8} {'speed':>5} {'start':12} {'laps':>4} {'off':>4} {'center cm':>9} "
          f"{'LOST %':>6} {'stop %':>6}  result")
    for r in results:
        print(f"{r['track']:8} {r['speed']:5.0f} {r['start']:12} {r['laps']:4} {r['off_track']:4} "
              f"{r['center_cm']:9.2f} {r['lost_pct']:6.1f} {r['stopped_pct']:6.1f}  {r['result']}")
    failed = [r for r in results if r["result"] == "FAIL"]
    print(f"\n{len(results) - len(failed)} of {len(results)} runs passed")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"benchmark_sim_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["settings"])
        w.writeheader()
        for r in results:
            w.writerow({**r, "settings": " ".join(args.set)})
    print(f"Saved {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
