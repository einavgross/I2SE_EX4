"""Race benchmark (SRS FR-28): replay recorded real races through the lane follower.

    python benchmark_races.py                              # every race in races/ (100+ frames)
    python benchmark_races.py --since 2026-12-22           # only races from that day on
    python benchmark_races.py 2026-12-23_21-22-53          # one or more races by name
    python benchmark_races.py --compare lookahead=26.0     # this version vs. a changed setting

Each race in races/<date_time>/ has the camera video (original.mp4) and what the car was
told every frame (commands.csv). Every frame of the video goes through the real car's lane
follower (run_car.real_lane_follower, controller/tuning.py), with the real time between
frames, at the race's speed limit (the highest speed it sent).

Per race:
    LOST %        frames on which the line was lost (but the car still drove)
    stopped %     frames on which the car stopped (lost too long, or off the mat)
    lock          frames at full lock (wheel below 5 or above 95 %)
    jerk          mean wheel change per frame (%), big = wheel steps over 10 % in one frame
    match %       frames within 3 % of the wheel the car was really sent: 100 % means this
                  is the code that drove the race (until the car's path changes)
With --compare, the race is replayed again with the changed settings, and `changed` counts
the frames whose wheel differs by more than 15 %.

A replay is open loop: the video does not change when the commands do. A different
command does not move the car differently, so after the first frames where two versions
differ, compare what each one decides on the same picture, not where the car would go.
Results are printed and saved to runs/benchmark_races_<date_time>.csv.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from benchmark_sim import parse_settings

ROOT = Path(__file__).resolve().parent
RACES = ROOT / "races"


def replay(job):
    """Replay one race with these settings: (race folder, settings) -> per-frame wheel and state."""
    race, settings = job
    import cv2
    import run_car
    from car import protocol
    rows = list(csv.DictReader(open(race / "commands.csv")))
    times = [float(r["time"]) for r in rows]
    limit = max(float(r["speed"]) for r in rows) or 20.0
    cap = cv2.VideoCapture(str(race / "original.mp4"))
    ctl, wheels, states = None, [], []
    for i, t in enumerate(times):
        ok, frame = cap.read()
        if not ok:
            break
        if ctl is None:
            ctl = run_car.real_lane_follower(frame.shape[1], frame.shape[0], protocol.VIDEO_FPS)
            ctl.log_events = False
            for name, value in settings.items():
                if not hasattr(ctl, name):
                    raise SystemExit(f"{name}: the lane follower has no setting with this name")
                setattr(ctl, name, value)
        elif i:
            ctl.dt = min(max(t - times[i - 1], 0.01), 0.2)   # as run_car.py: the real time
        ctl.max_speed, ctl.min_speed = limit, run_car.CURVE_SPEED * limit
        wheel, _ = ctl(frame)
        wheels.append(wheel)
        states.append(ctl.state)
    logged = [float(r["wheel"]) for r in rows[:len(wheels)]]
    return dict(wheels=wheels, states=states, logged=logged, seconds=times[len(wheels) - 1] if wheels else 0.0)


def score(rep):
    w, n = np.array(rep["wheels"]), max(len(rep["wheels"]), 1)
    steps = np.abs(np.diff(w)) if len(w) > 1 else np.zeros(1)
    states = rep["states"]
    return dict(frames=len(w), seconds=round(rep["seconds"], 1),
                lost_pct=round(100 * sum(s == "LOST" for s in states) / n, 1),
                stopped_pct=round(100 * sum(s.endswith("STOPPED") for s in states) / n, 1),
                lock=int(((w < 5) | (w > 95)).sum()), jerk=round(float(steps.mean()), 2),
                big=int((steps > 10).sum()),
                match_pct=round(100 * float(np.mean(np.abs(w - np.array(rep["logged"])) < 3)), 0))


def find_races(names, since, min_frames):
    if names:
        races = [RACES / n for n in names]
        missing = [r.name for r in races if not (r / "commands.csv").exists()]
        if missing:
            raise SystemExit(f"not found in {RACES}: {', '.join(missing)}")
        return races
    races = []
    for r in sorted(RACES.glob("*/commands.csv")):
        if since and r.parent.name < since:
            continue
        if (r.parent / "original.mp4").exists() and sum(1 for _ in open(r)) - 1 >= min_frames:
            races.append(r.parent)
    return races


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("races", nargs="*", help="race folder names in races/ (default: all)")
    ap.add_argument("--since", help="only races from this date on, e.g. 2026-12-22")
    ap.add_argument("--min-frames", type=int, default=100, help="skip shorter races")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                    help="change a lane follower attribute for the replay, e.g. lookahead=26.0")
    ap.add_argument("--compare", nargs="*", default=None, metavar="NAME=VALUE",
                    help="also replay with these changes and count the frames that differ")
    ap.add_argument("--jobs", type=int, default=None, help="races in parallel (default: all cores)")
    ap.add_argument("--out", default=str(ROOT / "runs"), help="folder for the CSV")
    args = ap.parse_args(argv)
    base = parse_settings(args.set)
    other = None if args.compare is None else {**base, **parse_settings(args.compare)}
    races = find_races(args.races, args.since, args.min_frames)
    if not races:
        raise SystemExit(f"no races found in {RACES}")
    jobs = [(r, base) for r in races] + ([(r, other) for r in races] if other is not None else [])
    print(f"Replaying {len(races)} races" + (f" twice (compare {args.compare})" if other is not None else ""))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        reps = list(pool.map(replay, jobs))

    results = []
    for i, race in enumerate(races):
        r = {"race": race.name, **score(reps[i])}
        if other is not None:
            b = reps[len(races) + i]
            s = score(b)
            m = min(len(reps[i]["wheels"]), len(b["wheels"]))
            r.update(lost_pct_cmp=s["lost_pct"], stopped_pct_cmp=s["stopped_pct"], lock_cmp=s["lock"],
                     jerk_cmp=s["jerk"], changed=int((np.abs(np.array(reps[i]["wheels"][:m]) -
                                                            np.array(b["wheels"][:m])) > 15).sum()))
        results.append(r)

    head = f"{'race':20} {'s':>5} {'LOST %':>6} {'stop %':>6} {'lock':>4} {'jerk':>5} {'big':>4} {'match %':>7}"
    print("\n" + head + ("   | compare: LOST %  stop %  lock  jerk  changed" if other is not None else ""))
    for r in results:
        line = (f"{r['race']:20} {r['seconds']:5.0f} {r['lost_pct']:6.1f} {r['stopped_pct']:6.1f} "
                f"{r['lock']:4} {r['jerk']:5.2f} {r['big']:4} {r['match_pct']:7.0f}")
        if other is not None:
            line += (f"   |          {r['lost_pct_cmp']:6.1f} {r['stopped_pct_cmp']:7.1f} {r['lock_cmp']:5} "
                     f"{r['jerk_cmp']:5.2f} {r['changed']:8}")
        print(line)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"benchmark_races_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]) + ["settings", "compare"])
        w.writeheader()
        for r in results:
            w.writerow({**r, "settings": " ".join(args.set), "compare": " ".join(args.compare or [])})
    print(f"\nSaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
