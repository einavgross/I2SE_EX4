# I2SE_EX4 – The Amazing Race 🏎️
### Real-time Autonomous Control of a Mini FPV RC Car

An end-to-end, "need-to-work" framework that takes the live video feed from a mini FPV RC car, finds the lane, decides **Wheel** and **Speed**, and drives the car around a track with **no human in the loop**.

---

## 1. Problem Definition

A mini RC car carries a small first-person-view (FPV) camera and streams video of the track ahead. The track is a printed mat: a dark road, white edge lines, and a dashed center line.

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
- **KISS & fun** – any student (not only CS students) must be able to set it up and run it, using a simple web-based app on a smartphone.
- **Live demo** – it has to actually work in class, on the real car.

---

## 2. Project Scope

### In scope
1. **Lane detection on FPV video** – compute the middle line of the lane in real time and draw it (yellow) on the frame.
2. **Control overlay** – show the required Wheel % and Speed % on the video.
3. **Simulation** – a short technical review of existing FPV/driving simulators, then selecting or building one that looks and behaves as close as possible to the real car video and the car's control dynamics.
4. **Control loop** – a closed-loop controller (perception → decision → command) that drives the car in the simulation, then on the real car.
5. **Car interface** – sending Wheel/Speed commands to the RC car from the computer (based on the course's provided starting point).
6. **Smartphone web app** – a simple browser page to start/stop a run, see the live overlay and the current commands.
7. **Training mechanism & benchmark** – a way to tune the controller (parameters / model) and to score it, both in simulation and on recorded real videos.
8. **Testing strategy** – unit tests, offline video tests, simulation tests and on-track tests.
9. **Race recording** – for every race, save: the original video, the overlay video, and the CSV of commands.
10. **Live demo** in class and a short **results summary**.

### Out of scope
- Reverse driving, parking, or any manoeuvre other than lapping.
- Obstacle avoidance, other cars on the track, overtaking.
- Hardware changes to the RC car or its camera.
- Driving on roads other than the printed course track mats.
- General-purpose self-driving (traffic signs, pedestrians, etc.).

### Deliverables
| # | Deliverable | Location |
|---|-------------|----------|
| 1 | Problem definition & scope | this README |
| 2 | Software Requirements Specification | [docs/SRS.md](docs/SRS.md) |
| 3 | Technical review of simulations | `docs/` (TBD) |
| 4 | Simulation (chosen / built) | [sim/](sim/), [docs/SIMULATOR.md](docs/SIMULATOR.md) |
| 5 | Control-loop framework | [controller/](controller/), [docs/SIMULATOR.md](docs/SIMULATOR.md#3a-autonomous-mode-lane-follower) |
| 6 | Video overlay tool (lane center + Wheel/Speed) | [run_video.py](run_video.py), section 4.6 below |
| 7 | Training mechanism & benchmark | TBD |
| 8 | Testing strategy | TBD |
| 9 | Race recordings (original video, overlay video, CSV) | TBD |
| 10 | Recorded class demo | TBD |
| 11 | Results summary | this README (TBD) |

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
                                   │
                                   ▼
                         smartphone web app (start/stop, live view)
```

---

## 4. Quick Start – Simulator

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

### 4.6 Run the lane follower on a real FPV video

`run_video.py` is separate from the simulator. It runs the **same lane follower and controller** on a video recorded from the real car's camera:

```bash
python run_video.py vids/7.mp4              # preview window (SPACE pause, ESC stop) + save results
python run_video.py vids/7.mp4 --no-show    # no window, faster
```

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
- **Open loop.** In these videos a person drove the car, so the numbers describe what that car did, not what our controller would send. The lane follower only finds and draws the line, and its search behaviour is off.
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

It follows the dashed line only when at least 2 dashes are linked (a lone dark blob is often noise), and the wheel turns at most 300 %/s. If the dashes disappear for a moment (blur, glare, a worn dash), it keeps the car half a lane in from the limits (`FOLLOW LIMITS`, up to 1.5 s). If the line is lost for more than 0.8 s it **stops** (`LOST - STOPPED`) and continues by itself when the line is seen again. It does not search on the real car: searching relies on dead reckoning from the commands, which is wrong for the real car. In curves it slows to 80 % of the speed limit.

The live camera and track settings (`LIVE_CAMERA`, `LIVE_CONTROLLER` at the top of [run_car.py](run_car.py)) were measured on the races of 2026-12-16 (pink mat): camera tilt -1.5°, dashes every 4–8 cm, lane ~18 cm.

**Why the race of 2026-12-16 20:06 left the track**, and what was changed:

| Problem (from its video and commands) | Fix |
|---|---|
| Dashes on the pink mat are 4–8 cm apart, but were linked only up to 7 cm, so the "line" was often one dark blob (sometimes noise): the target jumped from frame to frame. | Link up to 12 cm; follow only 2+ linked dashes. Line found with 2+ dashes in 74 % of the frames instead of 49 %. |
| The derivative term amplified that noise: the wheel jumped up to 100 % in one frame (median jump 12 %). | Wheel limited to 300 %/s. Replaying the race: largest jump 12 %, never at full lock (before: 8 frames). |
| Phantom U-turns at full lock (`TURNING AROUND`), from a memory of the line built by dead reckoning, which is wrong for the real car. | No memory, no search on the real car: it stops when the line is lost. |
| Camera tilt calibrated on the recorded videos (+1.6°); the live camera points higher. | Tilt -1.5°, measured from the races (lane limits parallel). |
| 30 % was ~30–45 cm/s (up to 60): too fast for the low camera and the video delay; it crossed the mat in 2 s. | Starts at 20 %, 80 % of that in curves. |

**Smoother steering, same speed in turns** (from the races of 2026-12-16 20:44, the best so far, and 2026-12-20). The wheel jerks came from three places: a misread dash or limit moving the target by 20–50° in one frame, `FOLLOW LIMITS` taking one limit for the other (the target flipped from +49° to -38°), and the derivative term amplifying dash noise. Most stops came at full right lock: in a tight turn the line leaves the view for a moment. Instead of slowing the wheel or the car (which made the turns too slow), the target is filtered:

| Setting (`LIVE_CONTROLLER`) | What it does |
|---|---|
| `target_jump_deg=8`, `limits_jump_deg=4` | The target angle moves at most 8° per frame (4° on the limits). A misread is absorbed; a real curve passes in a few frames. |
| `limits_max_dev_deg=15` | A limits target more than 15° from where the car is steering is not trusted. |
| `d_tau_s=0.1` | The derivative term is low-passed. |
| `speed_rate=20` | The speed changes at most 20 %/s (still 80 % of the limit in curves). |
| `hold_s=0.8` | Line lost: keep the last wheel for 0.8 s (was 0.3 s) before stopping. |

Replaying three races, the wheel jerk dropped by 40 %, wheel jumps over 10 % per frame by 50–60 %, and full-lock frames by up to half, at the same speed. In the simulator (20 fps, 0.25 s delay, a normal and a tighter track, 20–30 %) it drives the same laps as before, with no line crossed. Time filtering of the target was tried and dropped: its lag made the car leave a tight track at 30 %. The checks are in `tests/test_smoothing.py`.

**Damaged video.** In the race of 2026-12-21 14:46 the car left the track in a left turn that it drove perfectly 15 s later. A video frame was lost on the Wi-Fi. H.264 builds each frame on the ones before it, so the next 0.4 s of pictures were smeared: shifted blocks, whose edges the follower read as dashes. They pulled the wheel from 12 % back to 33 % in the middle of the turn. When the clean picture came back, the line was out of view, and the car held the straightened wheel for 0.8 s and drove over the outer line. Three defences:

| Where | What it does |
|---|---|
| Receiver (`DamageGate` in [car/protocol.py](car/protocol.py)) | After a lost or incomplete frame, or a decoder error, the pictures are decoded but not shown to the controller until the next keyframe (one a second on the car). The car keeps its last command meanwhile. After 1.2 s without a keyframe the pictures are let through anyway. The status line counts the pictures held back. |
| Lost hold (`hold_peak_s=0.3`) | When the line has been lost for more than 0.1 s, the car keeps the hardest turn of the last 0.3 s on the side it is turning, not the last wheel. A misread just before the loss cannot straighten it in a turn. |
| Dash chain (`fan_back_cm=1.0`) | A chain of dashes that comes back toward the car by more than 1 cm is not the lane line, and is not followed. In that race the block edges made such chains. |

Allowing longer dashes (10 cm instead of 8) was also tried: the dashes seen across the view in that turn measure 8–10 cm. It was dropped: those dashes were also too far ahead to start a line, and on the other races it doubled the frames at full lock. The checks are in `tests/test_damaged_video.py`.

**Where the dashed line can be.** In the race of 2026-12-21 20:36 (new track), the car lost the dashed line in the middle of a left turn. It then followed two small pieces of the outer limit line, which ran across in front of it, drove straight off the mat, and then followed lines on the floor. The car always follows the dashed middle line, and it now looks for it only where it can be:

| Setting (`LIVE_CONTROLLER`) | What it does |
|---|---|
| `start_max_right_cm=18` | While the line is being followed (seen in the last second), its first dash must be within 18 cm of the car's axis. 12 cm was tried: it lost real lines in turns. |
| `dash_max_right_cm=25` | While following, dashes more than 25 cm to the side are ignored (other loops of the track). At the start, or after the line was lost for more than a second, the whole width is searched: a car put down at an angle sees the line far to the side, and would otherwise never start. |
| `mat_hsv` | Dashes count only on the pink mat. Lines and seams on the floor beyond the track are ignored. |
| `cross_max_deg=60` | A line of only 2 small dashes (under 1.6 cm²) running more than 60° across the car is a solid line broken into pieces, and is not followed. The pieces in that race were ~1 cm² and ran at 76–90°. Real dashes in a hairpin are larger, or there are 3 or more of them. |

Replaying that race, the car no longer follows the limit line or the floor. It drives between the limits and keeps the turn when the line is lost. On the other races the wheel jerk is unchanged or lower, and the car now stops in the frames where no mat is in view, instead of following marks on the floor. In the simulator (both tracks, 20–30 %, three starts) it drives the same laps, with no line crossed. The checks are in `tests/test_dash_rules.py`.

**Lane topology and robust curve fitting.** All tuning constants for this are in [controller/tuning.py](controller/tuning.py) (`PERCEPTION`).

| Check | What it does |
|---|---|
| Topology | On every scanline across the lane: left limit < dashed line < right limit. A limit with more than 20 % of its points on the wrong side of the dashed line (it crosses or folds over it) is dropped. |
| Folded lines | A line whose heading turns more than 8° per cm in total (zigzag, folded back) is rejected. Good lines in the races: 99 % under 4.7°/cm. |
| Robust fit | The dashed line is fitted with a degree-2 curve along its length, with the Huber loss, so one dash off the line barely moves it. The car steers by the fitted curve, only over the dashes seen (no extrapolation). |
| Curvature bound | A fitted line sharper than a 8 cm radius is not the lane: the car turns no tighter than ~10 cm. Good lines: 99 % under 0.09 /cm. |
| Faint dashes | Far, blurred dashes on a bright part of the mat are not dark enough for the global threshold, and the line was lost just before a sharp corner. Blobs darker than 80 % of the mat around them (4 cm) are added as extra dashes, in their own mask, so they never merge with the other dashes or lines. |
| Sharp corners | Dashes are linked with at most 40° of turn, but at the ~90° corners the line turns ~45° per dash, so the chain stopped at the corner and pointed straight on. When no dash continues a line of 2+ dashes, the next one may turn up to 60°, if it is within 9 cm and a full-size dash (≥ 1.6 cm²; pieces of the solid lines are ~1 cm²). |
| Jump | Compared over the first 12 cm of the new line only: a jump to another line moves all of it, while a corner coming into view bends away further on. A line more than 8 cm from the last accepted one (moved with the car's estimated motion, checked for 0.15 s) is a jump to another line, and is rejected. Comparing without the car's motion rejected real lines at speed. |

Replaying four races, the frames at full lock dropped by 40–50 % and the wheel jerk rose by about 10 %. In the simulator (both tracks, 20–30 %, three starts) it drives the same laps, with no line crossed. Using the fit only for the checks, while steering by the raw dashes, made the car leave the tight track at 30 %. The checks are in `tests/test_lane_topology.py`.

**Curvature-aware steering and speed.** The constants are in [controller/tuning.py](controller/tuning.py) (`CONTROL`).

| Part | What it does |
|---|---|
| Pure pursuit | The car steers by the curvature of the arc from the car to the look-ahead point on the fitted line: κ = 2 sin α / L, with L kept within 22–30 cm. A nearer point would swing the wheel for a small sideways error; a farther one (the chain starts beyond the look-ahead, for example after a yawed start) would steer too little. |
| κ filter | κ is low-passed (EMA, 0.03 s). In one frame it may move at most 0.04 /cm, or 0.005 /cm while following the solid lines. A real sharp corner moves κ by 0.02–0.03 per frame, so it passes. |
| Slew rate | The wheel moves at most 15 % per frame (and still at most 300 %/s). |
| Speed | v = clip(v_max / (1 + 10 · \|κ\|), v_min, v_max), with v_min = 80 % of the limit. At a 30° target this reaches v_min, like the old rule. With 2–4 the car took the corners too fast, and the simulator left the track at 30 %. |

Replaying four races, the wheel jerk dropped by 7–24 % compared with step 1. In the simulator (both tracks, 20–30 %, three starts), no line is crossed. A longer EMA (0.05 s) made the simulator swing at 30 %. The tests are in `tests/test_curvature_control.py`.

**When the line is lost: a held estimate, then a safe stop.** The constants are in [controller/tuning.py](controller/tuning.py) (`STATE`), and the filter is in [controller/lane_state.py](controller/lane_state.py).

| Part | What it does |
|---|---|
| Kalman filter | Tracks where the line is, 12 cm ahead of the rear axle: its sideways offset e_y and its heading e_psi. Each frame it is predicted from the steering and speed sent and the line's last curvature, then corrected by the fitted line. A measurement far from the estimate (more than 4 sigma) is ignored for up to 2 frames. |
| Hold | With no line in view, the car keeps driving along the filter's held line (drawn in orange). Its uncertainty, trace(P), grows each frame. |
| Stop | `LOST - STOPPED` (Speed 0) when trace(P) > 150 for 3 frames in a row, about 1 s after the loss (`high_uncertainty`), or at once when less than 30 % of the view near the car is the pink mat (`off_track`). On the mat that share is 64 % or more; off it, 0 %. |
| Re-acquire | The wheel moves from the held value to the new one over 0.2 s, on top of the slew limits. |
| Reason | The reason is shown on the overlay (`LOST: no_center`, `LOST: low_conf`, `LOST - STOPPED: high_uncertainty` / `off_track`) and printed on the console when it changes. `no_center`: no dashed line in view. `low_conf`: a line was found but failed the checks. |

Replaying six races, the wheel jerk dropped on five of them and the frames at full lock on five. In the simulator (both tracks, 20–30 %, three starts), no line is crossed. Measuring the line at the rear axle instead of 12 cm ahead made the simulator cross lines: a line seen at a steep angle, extended back to the axle, gave offsets of 45 cm. The tests are in `tests/test_lane_state.py`.

**Safe recovery** (`RECOVERY` in [controller/tuning.py](controller/tuning.py)). In race 2026-12-22 00:24 the car lost the line in a sharp right curve while it crossed the line at a steep angle. Extended to 12 cm ahead, those lines put the held line 24 cm to the left, so the car swung left (wheel 70 → 13), then back. It also came back to full speed on the first frame it saw a line again.

| Part | What it does |
|---|---|
| Turn hold | While lost, the wheel holds its smoothed value from just before (0.15 s), going back toward straight only slowly (time constant 1.5 s). The Kalman filter still decides when to stop. |
| Hysteresis | After a loss, Speed stays at v_min (the curve speed) until the line has been seen on 4 frames in a row. |
| Steep lines | A line more than 60° across the car does not update the filter (its uncertainty goes back to one measurement's: the line is in view). A held line that leaves the view is not drawn. |
| Tightening turn | Races 2026-12-22 00:51 and 01:03: at sharp corners next to the mat edge the line leaves the view while the turn is still tightening, and the smoothed wheel (~72) was too little. The hold takes the hardest turn of the last 0.3 s instead (same side, ~85–90), keeps it for 0.4 s, then eases off as above. |
| Wide view on the turning side | While the smoothed wheel is more than 20 from straight, dashes up to 40 cm and chain starts up to 30 cm to that side are accepted (instead of 25 / 18 cm). The other side stays narrow. In race 01:03 at 0:16 this finds the line far to the right again, where the car had stopped. |
| Outliers | Rejected: a chain that comes back toward the car by more than 3 cm, and for at most 2 frames in a row, a line whose target is nearer than the view or flips to the other side by more than 45°. |

Replaying seven races, the wheel jerk dropped on all of them, the big wheel steps (more than 10 % per frame) by about half, and the frames at full lock from 109 to 12 on the 2026-12-16 race. In the simulator (both tracks, 20–30 %, three starts), no line is crossed.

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
python benchmark_sim.py                       # simulator: 4 tracks x 20/30 % x 3 starts, 60 s each (~2-3 min)
python benchmark_races.py --since 2026-12-22  # replay the recorded races in races/
```

**`benchmark_sim.py` (SRS FR-27)** drives the simulator made like the real car (low camera, pink mat, 18 cm lane, 0.25 s delay). The tracks are `default`, `oval`, `small` (the default track at 80 %) and `corners` (90° corners both ways, 10 cm radius, about the tightest the car can turn). Each run starts centred, or 5 cm off at 30° on either side. It reports laps, off-track events, the mean distance from the lane centre, and how often the line was LOST or the car stopped. A run **passes** with at least one lap and no off-track event. The exit code is 1 if any run fails. Options: `--tracks`, `--speeds`, `--seconds`.

**`benchmark_races.py` (SRS FR-28)** replays every recorded race (`races/<date_time>/original.mp4`) through the lane follower, with the real time between frames and the race's speed limit. Per race it reports how often the line was LOST or the car stopped, frames at full lock, wheel jerk, and `match %`: how often the replay sends the same wheel as the car really got (100 % = this is the code that drove that race). With `--compare NAME=VALUE` it replays again with a setting changed and counts the frames where the wheel differs by more than 15 %. A replay is open loop: the video does not change when the commands do, so compare the decisions on the same pictures, not where the car would have gone.

Both accept `--set NAME=VALUE` to change a lane follower attribute, e.g. `--set lookahead=26.0`. Results are also saved to `runs/benchmark_*.csv`.

The simulator draws clean dashes, so it does not show everything that goes wrong on the real mat (dashes missing or blurred in sharp corners). The race replays do. The two together are the benchmark.

---

## 5. Project Roadmap
- [x] Create repository, define problem and scope (README)
- [x] SRS document
- [ ] Technical review of related simulations
- [x] Construct the simulation (first version – calibrate to the real car)
- [x] Control-loop framework in simulation (autonomous lane follower)
- [x] Overlay on real RC car video (lane center + Wheel + Speed) – first version, calibrate the camera
- [ ] Training mechanism & benchmark
- [ ] Testing strategy
- [ ] Races with full recordings (video, overlay video, CSV)
- [ ] Class demo
- [ ] Results summary

---

## License
Apache License 2.0 – see [LICENSE](LICENSE).
