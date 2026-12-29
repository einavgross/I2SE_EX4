# I2SE_EX4 – The Amazing Race 🏎️
### Real-time Autonomous Control of a Mini FPV RC Car

An end-to-end, "need-to-work" framework that takes the live video feed from a mini FPV RC car, finds the lane, decides **Wheel** and **Speed**, and drives the car around a track with **no human in the loop**.

---

## 1. Problem Definition

A mini RC car carries a small first-person-view (FPV) camera and streams video of the track ahead. The track is a mat with a lane: solid lines on both sides, and a dashed line in the middle. Our tracks are drawn by hand: **black lines on a pink mat**, lane about 18 cm wide.

**The problem:** design a real-time control loop that takes the FPV video and outputs steering and throttle commands, so the car completes **as many laps as possible in 1 minute without leaving its lane**.

**Inputs**
- A live FPV video stream from the car (or a recorded FPV video / a simulation video while developing).

**Outputs (every video frame)**
- **Wheel** – steering command in percent: `0%` = full left, `50%` = straight, `100%` = full right (e.g. `55%` = a bit right of forward).
- **Speed** – throttle command in percent: `0%` = stop, `100%` = full speed. No reverse.
- A **visual overlay** on the video: the detected lane center (in yellow) and the current Wheel / Speed values.
- A **log** (CSV) of `<time, frame, wheel, speed>` at the original video frame rate.

**Success criteria**
| Level | Criterion |
|-------|-----------|
| Pass (minimum) | One full lap of the given track in **under 1 minute**, staying in the lane the whole time. |
| Goal | The **largest number of laps in 1 minute** without leaving the lane. |
| Robustness | Still works if the track layout changes (the actual race track may differ). |

**Constraints**
- **Real time** – decisions must keep up with the camera frame rate.
- **Autonomous** – the computer does all the driving; nobody touches the remote.
- **KISS & fun** – any student (not only CS students) must be able to set it up and run it.
- **Live demo** – it has to actually work in class, on the real car.

---

## 2. Project Scope

### In scope
1. **Lane detection on FPV video** – compute the middle line of the lane in real time and draw it (yellow) on the frame.
2. **Control overlay** – show the required Wheel % and Speed % on the video.
3. **Simulation** – a short technical review of existing FPV/driving simulators, then selecting or building one that looks and behaves as close as possible to the real car video and the car's control dynamics.
4. **Control loop** – a closed-loop controller (perception → decision → command) that drives the car in the simulation, then on the real car.
5. **Car interface** – sending Wheel/Speed commands to the RC car from the computer (based on the course's provided starting point).
6. **Training mechanism & benchmark** – a way to tune the controller (parameters / model) and to score it, both in simulation and on recorded real videos.
7. **Testing strategy** – unit tests, offline video tests, simulation tests and on-track tests.
8. **Race recording** – for every race, save: the original video, the overlay video, and the CSV of commands.
9. **Live demo** in class and a short **results summary**.

### Out of scope
- Reverse driving, parking, or any manoeuvre other than lapping.
- Obstacle avoidance, other cars on the track, overtaking.
- Hardware changes to the RC car or its camera.
- Driving anywhere else than on the track mats.
- General-purpose self-driving (traffic signs, pedestrians, etc.).

### Deliverables
| # | Deliverable | Location |
|---|-------------|----------|
| 1 | Problem definition & scope | this README |
| 2 | Software Requirements Specification | [docs/SRS.md](docs/SRS.md) |
| 3 | Technical review of simulations | [docs/SIMULATION_REVIEW.md](docs/SIMULATION_REVIEW.md) |
| 4 | Simulation (built) | [sim/](sim/), [docs/SIMULATOR.md](docs/SIMULATOR.md) |
| 5 | Control-loop framework | [controller/](controller/), [docs/SIMULATOR.md](docs/SIMULATOR.md#3a-autonomous-mode-lane-follower) |
| 6 | Video overlay tool (lane center + Wheel/Speed) | live: [run_car.py](run_car.py) (4.7); recorded video: [run_video.py](run_video.py) (4.6) |
| 7 | Training mechanism & benchmark | [docs/TESTING.md](docs/TESTING.md) (sections 3, 4 and 6), [benchmark_sim.py](benchmark_sim.py), [benchmark_races.py](benchmark_races.py) |
| 8 | Testing strategy | [docs/TESTING.md](docs/TESTING.md), [tests/](tests/) |
| 9 | Race recordings (original video, overlay video, CSV) | [Google Drive folder](https://drive.google.com/drive/folders/1vsrrBhQQ7AQ6QtSb6NhVcMfzxJEdWipF), described in [Race recordings](#race-recordings) |
| 10 | Recorded class demo | **to be done** |
| 11 | Results summary | section 5 below |

---

## 3. System Overview (high level)

```
 ┌──────────────┐  video   ┌──────────────┐ lane center ┌──────────────┐ wheel/speed ┌──────────────┐
 │ FPV camera / │ ───────▶ │  Perception  │ ──────────▶ │  Controller  │ ──────────▶ │ RC car /     │
 │ video / sim  │          │ (lane finder)│             │ (steer+speed)│             │ simulation   │
 └──────────────┘          └──────────────┘             └──────────────┘             └──────────────┘
                                   │                            │
                                   ▼                            ▼
                         overlay video (yellow center    CSV log <time, frame,
                         line + Wheel/Speed text)        wheel, speed>
```

---

## 4. Quick Start

New here? Do 4.1 and 4.2 to drive the simulator. With the real car, continue at 4.7.

A lightweight 2D-to-FPV simulator: a top-down track map is turned into a low-angle front camera view with a homography, and a simple RC car model drives on it. A black dashed middle line runs along the lane center; in autonomous mode (`TAB`) the car follows it on its own. Drive it yourself first, then plug in your own controller that gets camera frames and sends back `(wheel, speed)`.

### 4.1 One-time setup (first time only)

1. Install **Python 3.9 or newer** from [python.org](https://www.python.org/downloads/). On Windows, tick **"Add Python to PATH"** in the installer.
2. Get the code:
   ```bash
   git clone https://github.com/einavgross/I2SE_EX4.git
   ```
   Or, on GitHub: **Code → Download ZIP**, then unzip it.
3. Open a terminal **inside the project folder** (the folder that contains `run_sim.py`):
   - **Windows:** open the folder in File Explorer, type `cmd` in the address bar, press Enter.
   - **macOS / Linux:** open Terminal, type `cd ` (with a space), drag the folder into the window, press Enter.
   - **VS Code:** *File → Open Folder…*, then *Terminal → New Terminal*.
4. Install the libraries (NumPy, OpenCV, Pygame, pytest):
   ```bash
   pip install -r requirements.txt
   ```
   If `pip` is not found, use `python -m pip install -r requirements.txt` (on macOS: `python3 -m pip ...`).

### 4.2 Every time you want to run the simulation

1. Open a terminal **in the project folder** (as in step 3 above).
2. Run:
   ```bash
   python run_sim.py
   ```
   On macOS / Linux, use `python3` if `python` is not found.
3. A window opens. Click it once so it receives your keys, then drive:

   | Key | Action |
   |-----|--------|
   | `↑` / `↓` | Raise / lower speed. The speed is kept. |
   | `←` / `→` | Steer. The wheel springs back to center. |
   | `0` … `9` | Speed preset (0 % … 90 %) |
   | Mouse | Drag the Wheel / Speed bars |
   | `SPACE` | Emergency stop |
   | `G` | Guide line on/off (only on tracks with `center_line_on_mat: false`) |
   | `T` | Clear the trail |
   | `TAB` | Autonomous on/off |
   | `R` | Reset |
   | `ESC` / `Q` | Quit |

4. Close the window (or press `ESC`). The terminal prints the result, for example:
   `time 20.5s | laps 1 [18.40s] | off-track events 4`

### 4.3 Other ways to run it

```bash
python run_sim.py --track oval             # use another track map (from sim/tracks/)
python run_sim.py --auto                   # start in autonomous mode (TAB toggles)
python run_sim.py --auto --speed 60        # autonomous at 60 % (default 30 %)
python run_sim.py --record                 # also save original video, overlay video and CSV to runs/<date_time>/
python run_sim.py --headless --seconds 60  # 1-minute autonomous race, no window, prints laps
python run_sim.py --help                   # list all options
python -m pytest -q                        # run the tests
```

Options can be combined, e.g. `python run_sim.py --track oval --auto --record`.

### 4.4 Troubleshooting

| Problem | Fix |
|---------|-----|
| `python` is not recognized | Reinstall Python with "Add Python to PATH" ticked, or try `py run_sim.py` (Windows) / `python3 run_sim.py` (macOS / Linux). |
| `ModuleNotFoundError: No module named 'cv2'` (or `pygame`) | Run step 4 of the setup again: `pip install -r requirements.txt`. |
| `can't open file 'run_sim.py'` | The terminal is not in the project folder. `cd` into the folder that contains `run_sim.py`. |
| The car does not react to keys | Click the simulator window once to give it focus. |
| The car does not move | Press `↑` or a number key: the speed starts at 0. Speeds below 10 % do not move the car. Check that `SPACE` (e-stop) is off. |

### 4.5 Plug in your own controller

```python
from sim import RCSim
sim = RCSim("default")                 # or "oval", or a path to your own track .json
frame = sim.reset()
while True:
    wheel, speed = my_controller(frame)   # wheel 0..100 (50 = straight), speed 0..100
    frame, info = sim.step(wheel, speed)
```

Full details are in [docs/SIMULATOR.md](docs/SIMULATOR.md): the API, the track map format and the car/camera parameters.

### 4.6 Run the lane follower on a recorded FPV video

`run_video.py` is separate from the simulator. It runs the **same lane follower and controller** on a video recorded from the real car's camera:

```bash
python run_video.py vids/7.mp4              # preview window (SPACE pause, ESC stop) + save results
python run_video.py vids/7.mp4 --no-show    # no window, faster
```

The videos are not in this repository. Take one from the [course folder](https://drive.google.com/drive/folders/1jj92klRiupMEFItmWtfEUqrbJhAcGD6k) and give its path.

For every frame it finds the black dashed middle line, draws the computed lane center in **yellow**, and measures what the car in the video is actually doing: its **Wheel** and **Speed**. It saves to `runs/<video>_<date_time>/`:

| File | Content |
|------|---------|
| `original.mp4` | the input video (copied) |
| `overlay_<n>.mp4` | the yellow followed line + the car's measured Wheel % / Speed % on every frame, named after the original (`overlay_7.mp4` for `7.mp4`) |
| `commands.csv` | `time, frame, wheel, speed`, one row per original video frame (measured Wheel % and Speed %) |

**Results:**
- `vids/7.mp4` (899 frames): the dashed line is found in 88 % of frames.
- `vids/6.mp4` (595 frames): 74 %. In the remaining frames the car in the video is far off the line, so no yellow line is drawn (state `LOST`).
- Processing speed: about 25 frames/s, which is about real time.

**Notes:**
- **Open loop.** In these videos a person drove the car, so the numbers describe what that car did, not what our controller would send. The commands of our controller are on the overlay of every race with the real car (4.7). The lane follower only finds and draws the line, and its search behaviour is off.
- **Wheel and Speed are measured, not commanded** ([controller/ego_motion.py](controller/ego_motion.py)). Corners on the floor in front of the car (dash corners, line edges) are tracked from frame to frame and mapped to the ground in cm. How fast the ground moves backward gives the car's speed, which is converted to Speed % with the car model (10 % dead band, 120 cm/s at 100 %). How fast the ground rotates gives the turn rate. The car model turns this into Wheel %: turn rate = speed × tan(steer angle) / wheelbase. A car can only turn while it rolls, so the turn rate also gives a minimum speed. When the car stands still its steering can't be seen, so the last Wheel is kept. In the simulator the typical error is about 2–4 points for both. On the real videos Speed reads 0 % while the car stands still and about 11–27 % while it drives, and Wheel goes low when the view turns left and high when it turns right.
- **Camera calibration** is in `CAMERA` at the top of `run_video.py`:
  - **Measured from the video:** the tilt (1.6°), from where the lane edges meet.
  - **Assumed:** the field of view (120°) and the camera height (6 cm). Measure the real car and update them. The measured speed scales with the camera height. Speed % also depends on the car's real top speed, and Wheel % on its wheelbase and steering lock (`CarParams` in `sim/car.py`). If the camera height is too low, the speed comes out too low and the Wheel too extreme.
- **Track settings** are in `CONTROLLER`, next to `CAMERA`. The hand-drawn track has dashes about 3.4 cm apart, which was measured.

### 4.7 Drive the real car and see its camera

[run_car.py](run_car.py) finds the real car (WLtoys 1:64 FPV, Wi-Fi name `WL_FPV_CAR_...`), shows its live camera and lets you drive it with the keyboard, or lets the lane follower drive it (`TAB`).

1. **While you still have internet**, install the libraries: `pip install -r requirements.txt`.
2. Turn the car on. Close the phone app (only one device should control the car).
3. Connect the computer's Wi-Fi to `WL_FPV_CAR_...`. "No internet" is normal.
4. First time: test the connection. This never moves the car: `python run_car.py --check`
5. Drive: `python run_car.py`. For the first drive, **hold the car's wheels off the ground**.

You can also start the program first and connect the Wi-Fi later. To practise without a car, run `python run_car.py --demo`: it drives a pretend car (the simulator, so no reverse) through the same network protocol.

| Key | Action |
|-----|--------|
| `TAB` | Autonomous on/off: the lane follower drives at the speed limit. Any arrow key takes back control. |
| `↑` / `↓` | Raise / lower the speed. The speed is kept. `↓` stops at 0; release and press it again for reverse. |
| `←` / `→` | Steer. The wheel springs back to center. |
| `1` … `9`, `0` | Speed limit 10 % … 90 %, 100 % (starts at 20 %). Also the autonomous speed. If the car does not move at 20 %, press `3`. |
| `,` / `.` | Steering trim, if the car does not drive straight |
| `L` | A lap by hand; from then on, laps are counted from this place. Normally not needed: laps are counted automatically. Works with any keyboard language. |
| `BACKSPACE` | Race time and laps back to 0 |
| `F` | Light filter on/off (section 4.8) |
| `SPACE` | Emergency stop on/off. The speed goes back to 0. |
| `ESC` | Quit (stops the car) |

The car is also told to stop, and the speed goes back to 0, when the window loses focus, the video is lost or the program stops responding. Autonomous mode turns off then too.

**Lane follower on the live stream.** On every camera frame (manual or autonomous) the lane follower looks for:
- the **dashed middle line**, drawn in **yellow**: the line it follows;
- the **left limit** (blue) and the **right limit** (red): the solid lines. Each is placed left or right by its distance from the dashed line, about half a lane, measured at right angles to the line. The lane width is learned while driving.

What it does when things are not perfect:

| Situation | What the car does | Shown as |
|---|---|---|
| Dashes disappear for a moment (blur, a worn dash) | Stays half a lane in from the solid lines | `FOLLOW LIMITS` |
| The line is lost | Keeps turning as it did, at the lower curve speed | `LOST` |
| Lost on a straight or in a gentle curve | Stops after about 0.8 s | `LOST - STOPPED: high_uncertainty` |
| Lost in a U-turn or a sharp corner | Finishes the turn blind: at most 120° more, or 4 s | `LOST` |
| Off the mat | Stops at once | `LOST - STOPPED: off_track` |
| The line is seen again | Goes on by itself | `FOLLOW` |

In curves it slows to 80 % of the speed limit. On straights it allows for its own delay, so that it does not zigzag; this assumes the steering trim it was measured with, so do not change the trim without a reason.

**Settings.** Everything that can be tuned is explained in [controller/tuning.py](controller/tuning.py). The camera and track settings (`LIVE_CAMERA`, `LIVE_CONTROLLER`) are at the top of [run_car.py](run_car.py).

**For a good race:** charge the car's battery fully, plug in the laptop, close heavy programs (Zoom, browsers), and close every old `run_car.py` window before you start it. On a track you draw yourself, use short dashes (3–4 cm) close together, and corners with a radius of at least 14 cm.

**Race time and laps.** The race time is shown at the top right of the window and in `overlay.mp4`, with the number of laps, the current lap time, and the last and best lap times. It starts with `TAB` (each `TAB` is a new race), or when driving by hand, with the first move. It stops when the race ends. Laps are counted automatically, without a start line ([controller/lap_counter.py](controller/lap_counter.py)): a lap is done when the car is back where the race began. It has then turned one full circle more to one side, and the walls and furniture look as they did at the start. A lap shows up about 0.4 s after the car passes that place, with the time it really passed. If the walls cannot be seen, laps are counted by the turning alone, later and less exactly. `L` counts a lap by hand. The videos play at the frame rate the camera really delivered (~19 a second, not the nominal 25), so the clock in them runs at the right speed.

**Races are saved.** Every race, from `TAB` until autonomous mode ends (`TAB`, an arrow key, `SPACE`, lost video or `ESC`), is saved to `races/<date_time>/`:

| File | Content |
|------|---------|
| `original.mp4` | the camera video |
| `overlay.mp4` | the same with the lane lines and the Wheel % / Speed % sent |
| `commands.csv` | `time, frame, wheel, speed`, one row per camera frame |
| `laps.csv` | `lap, lap_time, total_time`, if laps were driven |

`--demo` races are not saved (it is not the real car). `races/` is not uploaded to git (videos are large); copy the races you want to keep or hand in.

| Problem | Fix |
|---------|-----|
| Stays on "Searching" | The computer is not on the car's Wi-Fi. Windows may have switched back to your home network. |
| Stays on "Car found, waiting for video" | Windows Firewall is probably blocking the video: allow Python on **public** networks. |
| "UDP port 1234 is busy" | Close the other program that shows the car's video. |

In code: `link = CarLink().start()`, then `frame, number = link.latest()` and `link.drive(wheel, speed)` ([car/link.py](car/link.py)). Wheel and Speed use the same percent scale as the simulator. The protocol is described in [car/protocol.py](car/protocol.py).

### 4.8 Light filter

Uneven light, shadows and lamps mirrored in the mat make the pink mat and the black lines look different from place to place. A gentle software filter ([controller/light_filter.py](controller/light_filter.py)) evens this out before the mat and the lines are looked for. It does not touch the camera's settings, and works only on the ground the car reads (the region of interest), so it takes a few milliseconds at most. All three colours are multiplied by the same number, by 1.4 at most, so the colours stay what they are.

It is on by default. In `run_car.py`, `F` switches it while driving, and `--no-filter` starts without it. To make "off" the default, set `light_filter=False` in [controller/tuning.py](controller/tuning.py). The recorded `original.mp4` is never filtered, so every race can be compared both ways:

```bash
python compare_filter.py                       # the last race: a side-by-side video in runs/, and numbers
python compare_filter.py 2026-12-27_17-45-36   # another race, or a video file
python compare_filter.py --no-video            # only the numbers
python benchmark_races.py --since 2026-12-25 --compare light_filter=False   # many races, numbers only
```

### 4.9 Benchmarks

Two scripts score the real car's lane follower (the settings in [controller/tuning.py](controller/tuning.py)). Run them before a race, and after every change to the lane math.

```bash
python benchmark_sim.py                       # simulator: 4 tracks x 20/30 % x 3 starts, 60 s each (~3 min)
python benchmark_races.py --since 2026-12-22  # replay the recorded races in races/
```

- **`benchmark_sim.py`** drives the real car's settings in a simulator made like the real car, and counts laps and off-track events. Today **19 of 24 runs pass**, 11 of 12 at our race speed.
- **`benchmark_races.py`** shows what this version would decide on the recorded races. The simulator draws clean lines, so glare and worn dashes show up only here.

Both can try a changed setting without editing a file: `--set lookahead=26.0`, or `--compare lookahead=26.0`. How to read them, how the settings are tuned, and all results: [docs/TESTING.md](docs/TESTING.md).

---

## 5. Results

**The car drives full laps by itself, in 10 to 17 seconds, well under the required minute.** Best result so far: **5 laps in the first 52 seconds** of a race (2026-12-23 22:18), on a simple track that turns only one way. On our harder track, which bends both ways: **4 laps in the first 54 seconds** (2026-12-25 00:22).

Races with the real car, speed limit 20 %, nobody steering:

| Race | Track | Laps | Lap times | Laps in the first 60 s |
|---|---|---|---|---|
| 2026-12-22 01:34 | turns both ways | 3 | 15.5–16.7 s | 3 |
| 2026-12-23 21:12 | turns both ways | 5 | 14.0–15.1 s | 4 |
| **2026-12-23 22:18** | turns one way | 6 | 10.2–10.7 s | **5** |
| 2026-12-23 22:20 | turns both ways | 4 | 15.5–17.7 s | 3 |
| 2026-12-24 22:36 | turns both ways | 4 | 13.8–14.7 s | 4 |
| 2026-12-24 23:47 | turns both ways | 12 | 13.4–15.5 s | 4 |
| 2026-12-25 00:22 | turns both ways | 7 | 13.0–13.9 s (the 7th: 32.3 s, with a stop) | 4 |
| 2026-12-27 16:56 | turns one way, short dashes | 3 (41 s race) | 11.1–12.7 s | 3 |

The laps of the races up to 2026-12-24 were counted later from the recordings, with the lap counter that now runs live. These are our better races; others ended at a sharp corner. The table shows completed laps; whether a wheel touched a line has to be checked on the overlay videos.

### Race recordings

Our good races are on Google Drive: **[Race recordings](https://drive.google.com/drive/folders/1vsrrBhQQ7AQ6QtSb6NhVcMfzxJEdWipF)** (the videos are too large for GitHub). Each race has its own folder with `original.mp4` (the car's camera), `overlay.mp4` (the same with the lane center, Wheel and Speed) and `commands.csv`.

| Race | Laps | Video from an upper camera |
|---|---|---|
| [2026-12-22_01-34-45](https://drive.google.com/drive/folders/12hCL-BdaoDLqmagNzX1I7WSuIU0au09E) | 3 | `20261222_013444.mp4` |
| [2026-12-23_21-12-02](https://drive.google.com/drive/folders/1xtGXQvacG5CmPqlnzsvw8i4tn_gx1_EL) | 5 | – |
| [2026-12-23_22-18-55](https://drive.google.com/drive/folders/1WEpiTco0yrQvMzIFegBhxfkidaxLLWc8) | 6 | – |
| [2026-12-23_22-20-15](https://drive.google.com/drive/folders/185NHmC4ndk5bKHDezZ_U0YIJ2ydps6K9) | 4 | – |
| [2026-12-24_22-36-53](https://drive.google.com/drive/folders/1LxVo-d7eifWHufELvfmCFin1fjKUFv19) | 4 | `20261224_223651.mp4` |
| [2026-12-24_23-47-44](https://drive.google.com/drive/folders/1t8RPRenQAfYBOeHL3pAc0Q7_A6_Kdc8F) | 12 | – |
| [2026-12-25_00-22-44](https://drive.google.com/drive/folders/14uPxAWTgnoLMZx0VmzwbABVhKhRVv7vA) | 7 | `20261225_002244.mp4` |

> **Note:** some of the race folders also contain a video of the race taken from an upper camera (see the table). Its file name is the date and time it was filmed.

### In the simulator

19 of 24 benchmark runs pass (at least one lap in 60 s, never out of the lane), 11 of 12 at our race speed.

### What works and what does not

**What works well**
- Following the dashed line on two different hand-drawn tracks, also through U-turns where the line leaves the camera's view
- Straights without zigzag
- Counting laps without a start line, from the turning of the car and the view of the room
- Everything recorded: original video, overlay video and commands, for every race

**What does not work yet**
- **Very sharp corners** (radius under about 10–14 cm), especially with long dashes or glare. The latest fixes for these (2026-12-27) pass the tests and replays, but have not been confirmed on the car.
- **Other colours.** Only black lines on a pink mat are recognised, not a dark mat with white lines.
- **More speed.** Above 20 % the car leaves the lane at sharp corners.
- **A weak battery** makes the car slow, and it may stop in a U-turn.

---

## 6. Project Status
- [x] Repository, problem definition and scope (this README)
- [x] SRS document
- [x] Technical review of related simulations
- [x] Simulator
- [x] Control loop in the simulator (autonomous lane follower)
- [x] Overlay on video from the real car (lane center + Wheel + Speed)
- [x] Autonomous driving on the real car, with full recordings
- [x] Benchmarks in the simulator and on recorded races; tuning by hand
- [x] Testing strategy
- [x] Results summary
- [ ] Confirm the latest corner fixes on the real car
- [x] Links to the race recordings
- [ ] Recorded class demo

---

## 7. What Is Where

| Folder / file | Content |
|---|---|
| `run_sim.py`, `sim/` | the simulator |
| `run_car.py`, `car/` | the real car: connection, live view, autonomous races, recording |
| `run_video.py` | the line and the car's motion in a recorded video |
| `controller/` | the lane follower; all its settings are in `tuning.py` |
| `benchmark_sim.py`, `benchmark_races.py`, `compare_filter.py` | benchmarks and comparisons |
| `tests/` | 179 automatic tests |
| `docs/` | [SRS](docs/SRS.md), [simulation review](docs/SIMULATION_REVIEW.md), [simulator](docs/SIMULATOR.md), [testing](docs/TESTING.md) |
| `races/`, `runs/`, `vids/` | recordings, only on your computer (not uploaded to git); our good races are on [Google Drive](#race-recordings) |

---

## License
Apache License 2.0 – see [LICENSE](LICENSE).
