"""The benchmark scripts (SRS FR-27 / FR-28): fast checks of their parts."""
import csv

import cv2
import numpy as np
import pytest

import benchmark_races
import benchmark_sim


def test_settings_are_parsed_as_python_values():
    assert benchmark_sim.parse_settings(["lookahead=26.0", "search=False", "hold_peak_s=None"]) == \
        {"lookahead": 26.0, "search": False, "hold_peak_s": None}
    with pytest.raises(SystemExit):
        benchmark_sim.parse_settings(["lookahead=fast"])


@pytest.mark.parametrize("track", benchmark_sim.TRACKS)
def test_every_benchmark_track_builds(track):
    sim = benchmark_sim.make_sim(track)
    assert sim.track.lane_width == 18 and sim.reset().shape == (360, 640, 3)


def test_corners_track_has_sharp_corners_and_starts_on_a_straight():
    c = np.array(benchmark_sim.corners_centerline())
    h = np.degrees(np.arctan2(*np.diff(c, axis=0).T[::-1]))
    assert abs(h[0] - h[1]) < 1                         # the first points are on a straight
    assert np.ptp(c[:, 0]) == pytest.approx(150, abs=1)  # the U spans the mat


def test_one_simulator_run_reports_the_scores():
    r = benchmark_sim.run_one(("default", 20.0, (0.0, 0.0), 2.0, {}))
    assert set(r) >= {"laps", "off_track", "center_cm", "lost_pct", "stopped_pct", "result"}
    assert r["off_track"] == 0 and r["center_cm"] < 3


def test_unknown_setting_is_refused():
    with pytest.raises(SystemExit):
        benchmark_sim.run_one(("default", 20.0, (0.0, 0.0), 0.1, {"no_such_setting": 1}))


def test_race_replay_scores_a_recorded_race(tmp_path):
    """A tiny made-up race: pink mat with a dashed line, the car sent straight."""
    race = tmp_path / "2026-01-01_00-00-00"
    race.mkdir()
    frame = np.full((360, 640, 3), (180, 105, 255), np.uint8)
    for y in range(200, 360, 40):
        cv2.line(frame, (320, y), (320, y + 20), (20, 20, 20), 6)
    out = cv2.VideoWriter(str(race / "original.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 360))
    with open(race / "commands.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "frame", "wheel", "speed"])
        for i in range(10):
            out.write(frame)
            w.writerow([f"{i / 20:.3f}", i, "50.0", "20.0"])
    out.release()
    rep = benchmark_races.replay((race, {}))
    s = benchmark_races.score(rep)
    assert s["frames"] == 10 and 0 <= s["match_pct"] <= 100 and s["lock"] == 0
