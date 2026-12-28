# Testing Strategy, Tuning and Benchmark

How we check that the car will stay in its lane, how the settings are tuned, and what the results are today. It covers items 7 (training mechanism and benchmark) and 8 (testing strategy) of the assignment.

**The idea:** a mistake should be found at the cheapest level that can show it. A unit test takes milliseconds; a race takes a track, a charged battery and several people. But only the real car proves that it works.

| Level | What it answers | How | Time |
|---|---|---|---|
| **1. Automatic tests** | Does each part do what it should? Did a change break something? | `python -m pytest -q` | about 5 min |
| **2. Simulator benchmark** | Does the car drive laps without leaving the lane? | `python benchmark_sim.py` | about 3 min |
| **3. Replay of recorded races** | What would this version decide on real pictures? | `python benchmark_races.py` | minutes, depends on the number of races |
| **4. The real car** | Does it really work? | a race on the mat, see section 5 | about 10 min |

A change goes through the levels in this order, and is raced only after levels 1–3.

---

## 1. Why four levels

Each level sees what the others miss:

| | Car really moves | Real pictures | Repeatable | Without the car |
|---|---|---|---|---|
| Automatic tests | partly (simulator) | no | yes | yes |
| Simulator | yes | no (clean lines, no glare) | yes | yes |
| Replay | **no** | yes | yes | yes |
| Real car | yes | yes | no | no |

The simulator and the replays complete each other. In the simulator the car answers to our commands, but the picture is too clean. A replay has the real glare, shadows and blur, but the video does not change when the commands do: it shows what the car *would decide*, not where it *would end up*.

---

## 2. Automatic tests

**174 tests** in [tests/](../tests/), all passing on 2026-12-28. None of them needs the car.

| Area | Tests | Files |
|---|---|---|
| Simulator, camera, track, search, recording | 29 | `test_sim.py` |
| Connection to the car, live settings, race recording | 18 | `test_car.py` (with a pretend car on the network) |
| Damaged video after a lost frame | 7 | `test_damaged_video.py` |
| Finding the dashed line | 36 | `test_dash_rules.py`, `test_lane_topology.py`, `test_sharp_corners.py`, `test_long_dashes.py` |
| Uneven light, shadows, glare | 16 | `test_light_filter.py` |
| Steering and speed | 25 | `test_smoothing.py`, `test_curvature_control.py`, `test_straight_line.py` |
| Line lost: hold, stop, finish the U-turn | 24 | `test_lane_state.py`, `test_blind_turn.py` |
| Lap counter and video speed | 10 | `test_lap_counter.py` |
| The benchmark scripts | 9 | `test_benchmarks.py` |

To run one file: `python -m pytest -q tests/test_blind_turn.py`.

**Every failed race becomes a test.** When the car leaves the track, we find the cause in the recording, write a test that fails for that reason, and then fix it. So the same mistake cannot come back unnoticed. Examples:

| Race | What happened | Test |
|---|---|---|
| 2026-12-21 14:46 | A lost video frame smeared the picture | `test_damaged_video.py` |
| 2026-12-23 22:29 | A slow car was stopped in the middle of the U-turn | `test_blind_turn.py` |
| 2026-12-24 00:32 | Glare cut the border line into false dashes | `test_sharp_corners.py` |
| 2026-12-24 22:36 | Zigzag on straights | `test_straight_line.py` |
| 2026-12-27 17:01, 18:20 | Corners with long dashes were not followed | `test_long_dashes.py` |

The whole story of these races is in [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md).

---

## 3. Benchmark in the simulator

`python benchmark_sim.py` drives the real car's lane follower, with the real car's settings, in a simulator made like the real car: camera 6 cm above a pink mat, 18 cm lane, 0.25 s delay.

- **4 tracks:** `default`, `oval`, `small` (the default at 80 %), and `corners` (90° corners both ways, 10 cm radius: about the tightest the car can turn)
- **2 speed limits:** 20 % (used in our races) and 30 %
- **3 starts:** centred, and 5 cm off at 30° to either side
- **60 seconds** each, as in the race: 24 runs in all

**A run passes with at least one lap and no off-track event.** "Off track" means that the middle of the car is more than half a lane from the lane centre.

**Results on 2026-12-28: 19 of 24 runs pass.**

| Track | 20 %: passed | Laps in 60 s | 30 %: passed | Laps in 60 s | Mean distance from the lane centre |
|---|---|---|---|---|---|
| default | 3 of 3 | 2 | 3 of 3 | 4 | 1.4–1.9 cm |
| oval | 3 of 3 | 2 | 3 of 3 | 5 | 1.6–2.0 cm |
| small | 2 of 3 | 2 | 2 of 3 | 5 | 1.5–2.4 cm |
| corners | 3 of 3 | 1 | 0 of 3 | 2–3 | 2.0–3.4 cm |
| **All** | **11 of 12** | | **8 of 12** | | |

The two failures on `small` come from one hard start (5 cm off, turned 30° to the left). At 30 % the car leaves the lane on the sharp corners, which is why we race at 20 %.

---

## 4. Benchmark on real videos

Every race is recorded, so every version can be tried on every race.

```bash
python benchmark_races.py --since 2026-12-22                    # all races from that day on
python benchmark_races.py --compare light_filter=False          # this version against a changed setting
python compare_filter.py 2026-12-27_17-45-36                    # side-by-side video, light filter off | on
python run_video.py vids/7.mp4                                  # line detection on any video from the car
```

Per race it reports how often the line was lost or the car stopped, frames at full lock, how jerky the steering is, and how often it sends the same command as the car got in the race.

**What we look for before racing a change:**
1. On **good** races: the line is lost no more often, the car is never stopped where it drove well, and the steering is nearly unchanged.
2. On the **failed** race the change is meant for: the line is followed at the moment where it was lost.

Example, the corner fixes of 2026-12-27: over eight failed corners, the turn is seen in 70–100 % of the frames just before the failure (before: 0–9 % in five of them), while on six good races the steering changes by more than 5 % in only a few percent of the frames.

---

## 5. Tests on the real car

**Before each session**
1. Charge the car's battery fully. A weak battery makes the car slow, and it was the likely cause of several failed U-turns.
2. Plug in the laptop, and close Zoom, browsers and other heavy programs. The video should arrive at about 18–20 frames a second.
3. `python run_car.py --check`: tests the connection and the camera without moving the car.
4. Close every old `run_car.py` window and start it again. It loads the code only when it starts.
5. First drive after a change: hold the wheels off the ground, press `TAB`, and check that the steering follows the line and that `SPACE` stops the car.

**The race test**
1. Put the car in its lane, facing the driving direction. Speed limit 20 %.
2. Press `TAB`, and do not touch the car or the keyboard for 60 seconds.
3. Repeat 5 times. Once with the track turned around in the room (other light), and once on another track.

**Pass (from the assignment):** a full lap in under 1 minute, without leaving the lane. **Our target (SRS NFR-3):** in 4 of 5 attempts. **Goal:** as many laps as possible in 60 seconds.

Everything is saved to `races/<date_time>/`. Write down for each attempt:

| Race | Track and direction | Laps in 60 s | Left the lane? Where? | Notes (battery, light) |
|---|---|---|---|---|
| | | | | |

**Safety checks on the car**

| Check | Expected |
|---|---|
| `SPACE` while driving | Stops at once |
| Any arrow key in autonomous mode | Control goes back to the driver |
| Car driven off the mat | Motor off at once (`off_track`) |
| Window loses focus, or the program hangs | The car is stopped after 0.3 s without a new command |
| Video lost | The car is stopped, and autonomous mode goes off, after 1.5 s without a picture |

---

## 6. Tuning (the training mechanism)

The lane follower is **not a neural network**: it measures the line and computes the steering, so there is nothing to train from examples. What is "trained" are its settings, all with an explanation in one file, [controller/tuning.py](../controller/tuning.py). They are tuned by hand, in a fixed loop:

```
 record a race ──▶ find what went wrong ──▶ measure it in the recording
       ▲                                             │
       │                                             ▼
 race on the real car ◀── both benchmarks ◀── change one setting or rule
```

1. **Measure, don't guess.** Values come from recordings: the car's delay (0.2 s), how hard it turns (4.2°/s for 1 % of wheel on straights), how far it turns before it finds the line again (95 % within 113°).
2. **Change one thing**, and try it in both benchmarks without editing any file:
   ```bash
   python benchmark_sim.py   --set lookahead=26.0
   python benchmark_races.py --compare lookahead=26.0
   ```
3. **Keep it only if** it helps where it should and harms nowhere else. Several ideas were dropped at this point.
4. **Write a test**, and write the reason next to the setting.

**Not done:** an automatic search over the settings (SRS FR-26 names it as an example). `--set` and the pass count of `benchmark_sim.py` are what such a search would use.

---

## 7. What is covered, and what is not

| Requirement ([SRS](SRS.md)) | Checked by | Status |
|---|---|---|
| FR-3 – FR-7 lane detection | levels 1–4 | Works on our pink tracks. **Not** on a dark track with white dashes. |
| FR-8 – FR-12 control | levels 1–4 | Done |
| FR-13 – FR-14 same commands to car and simulator | level 1 | Done |
| FR-15 emergency stop | level 4 | Done (`SPACE`) |
| FR-16 – FR-21 overlay and recording | level 1 | Done |
| FR-22 – FR-25 simulator | levels 1–2 | Done |
| FR-26 – FR-28 tuning and benchmark | sections 3, 4, 6 | Benchmarks done, tuning by hand |
| NFR-2 at least 20 frames a second | timing on a laptop, 2026-12-27 | About 20 ms of computing per picture. The camera itself delivers 17–20 pictures a second. |
| NFR-3 one lap, 4 of 5 attempts | section 5 | **Still to be done formally.** Many races have full laps, see the results in the [README](../README.md). |
| NFR-4 stop when the video is lost for more than 0.5 s | level 1 | **Differs:** the program waits 1.5 s for the video. Without new commands the car stops after 0.3 s. |
| NFR-5 a new student can set it up in 15 minutes | – | **Not tested yet** |

**Known gaps**
- The corner fixes and the light filter of 2026-12-27 were checked at levels 1–3, but not yet on the car.
- Wi-Fi quality, a weak battery and tyre grip appear only at level 4.
- A replay cannot prove that the car would have made a corner.
