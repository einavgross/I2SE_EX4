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
| `L` | Lap: press as the car crosses the start line. Counts laps and lap times. |
| `BACKSPACE` | Race time and laps back to 0 |
| `R` | Show / hide the raw ROI crop in a corner (for setting the ROI) |
| `SPACE` | Emergency stop on/off. The speed goes back to 0. |
| `ESC` | Quit (stops the car) |

The car is also told to stop, and the speed goes back to 0, when the window loses focus, the video is lost or the program stops responding. Autonomous mode turns off then too.

**Lane follower on the live stream.** On every camera frame (manual or autonomous) the lane follower looks for:
- the **dashed middle line**, drawn in **yellow**: the line it follows;
- the **left limit** (blue) and the **right limit** (red): the solid lines. Each is placed left or right by its distance from the dashed line, about half a lane, measured at right angles to the line. The lane width is learned while driving.

It follows the dashed line only when at least 2 dashes are linked (a lone dark blob is often noise), and the wheel turns at most 300 %/s. If the dashes disappear for a moment (blur, glare, a worn dash), it keeps the car half a lane in from the limits (`FOLLOW LIMITS`, up to 1.5 s). If the line is lost for more than 0.3 s it **keeps driving and searches**, using the camera only, and goes back to following as soon as it sees the dashes:

1. `SEARCH: last side`: it turns toward the side where the line was last seen, for 1.5 s. When the car overshoots a curve, the line leaves the view on that side.
2. `SEARCH: limit lines`: it drives to a solid limit line in view. The dashed line is half a lane further on.
3. `SEARCH: scanning`: it turns at full lock toward the last side for 2.5 s, then drives straight for 1.5 s, and repeats.

It never gives up. Stop it with `SPACE` or an arrow key. It does not use a memory of the line or make U-turns, because those rely on dead reckoning from the commands, which is wrong for the real car. The camera alone cannot tell which way the race runs, so after a long search it may come back facing the wrong way. In the simulator, after a 1 s camera blackout this happened in 1 of 10 runs. In curves it slows to 80 % of the speed limit.

The live camera and track settings (`LIVE_CAMERA`, `LIVE_CONTROLLER` at the top of [run_car.py](run_car.py)) were measured on the races of 2026-12-16 (pink mat): camera tilt -1.5°, dashes every 4–8 cm, lane ~18 cm.

**Why the race of 2026-12-16 20:06 left the track**, and what was changed:

| Problem (from its video and commands) | Fix |
|---|---|
| Dashes on the pink mat are 4–8 cm apart, but were linked only up to 7 cm, so the "line" was often one dark blob (sometimes noise): the target jumped from frame to frame. | Link up to 12 cm; follow only 2+ linked dashes. Line found with 2+ dashes in 74 % of the frames instead of 49 %. |
| The derivative term amplified that noise: the wheel jumped up to 100 % in one frame (median jump 12 %). | Wheel limited to 300 %/s. Replaying the race: largest jump 12 %, never at full lock (before: 8 frames). |
| Phantom U-turns at full lock (`TURNING AROUND`), from a memory of the line built by dead reckoning, which is wrong for the real car. | No memory or U-turns on the real car. When the line is lost it searches with the camera only (see above). |
| Camera tilt calibrated on the recorded videos (+1.6°); the live camera points higher. | Tilt -1.5°, measured from the races (lane limits parallel). |
| 30 % was ~30–45 cm/s (up to 60): too fast for the low camera and the video delay; it crossed the mat in 2 s. | Starts at 20 %, 80 % of that in curves. |

**It never drives across a solid line.** Every frame, the bird's-eye view of the track is scanned from the bottom row (nearest the car) up. The solid lines are caught nearest first, and the nearest one on each side is a wall. Each wall is shown in blue (left) or red (right).

A line's side is decided by which side of it the car is on, not by where it appears in the picture. In a curve the outer limit runs across in front of the car, and it is still the outer wall.

- **Guard.** Before any command is sent (following, holding or searching), the arc the car would drive with that Wheel is checked against the walls for 25 cm ahead, keeping 1.5 cm from them. If the arc touches a wall, the nearest Wheel whose arc stays clear is sent instead, and the status shows `GUARD`. The arc it drives instead is drawn in orange. Walls are extended toward the car through the first ~12 cm, which the camera cannot see.
- **`FOLLOW WALL`.** When there are no dashes but a wall is in view, the car drives half a lane in from the wall, on its own side. It no longer drives toward the line.

In the simulator with no dashed line at all, the old search crossed the limits 14–18 times in 30 s and made no progress. The new code drove about 2.8 laps with no crossing. In normal driving the guard steps in on fewer than 1 % of frames.

What it cannot do:
- It cannot see a line it is blind to: after a full 1 s camera blackout the car can still leave the lane.
- It cannot undo a start where the car is already too close to a line and aimed at it: 3 cm from the line at 60°, the car's 10 cm turning radius and the 0.25 s delay make crossing unavoidable.

**Clutter beyond the limit lines is ignored.** In the races of 2026-12-20, chair wheels, shoes, boxes, floor marks and the other loops of the track (with their own dashed lines) sometimes drew the car off its lane. Three filters stop this:

| Filter | What it does |
|---|---|
| Mat | Dashes count only on the pink mat, and solid lines only next to it. The mat's hue is 155–175 with saturation ≥ 80 on every race day, while the floor and furniture have almost no colour. With no mat in view, nothing is followed. |
| Never across a line | The first dash must be visible from the car without looking across a solid line, and no link between two dashes may cross one. A straight line of sight is not used, because it would also drop the lane's own dashes around a curve. |
| Shorter window in turns | The more the wheel is turned, the closer the dashes must be: 50 cm going straight, 32 cm at full lock. In a turn the camera looks past the outer limit. The shortened window is drawn as a grey arc. |

Replaying four races, the followed dashed line was off the mat in 16, 41, 60 and 5 frames with the old code, and in 3, 0, 0 and 0 frames with the new code. On a simulated track with clutter, decoy dashed lines beyond both limits and gaps in the real dashed line, the car aimed at a decoy in 62 % of its following frames without the filters, and in 12 % with them.

A car put down outside the lane now stays outside it, still moving, and never crosses the limit line. Take over with the arrow keys to bring it back into the lane.

**Region of interest (ROI).** The algorithm reads only the lower part of each frame, where the track is: by default rows 55–100 % of the height and the full width. Desks, people and chairs above the track are never looked at. The window and the race videos still show the whole frame, with the ROI drawn as a thin grey box labelled `ROI`. The lane lines are mapped onto the full frame, so they stay aligned.

| Setting | Command line | Environment variable |
|---|---|---|
| Rows (fractions of the height) | `--roi-y 0.6,1.0` | `CAR_ROI_Y=0.6,1.0` |
| Columns (fractions of the width) | `--roi-x 0.05,0.95` | `CAR_ROI_X=0.05,0.95` |
| Raw ROI crop in a corner of the view | `--debug-roi` (or the `R` key) | `CAR_DEBUG_ROI=1` |

The ground the follower reads already ends 50 cm ahead, at about 58 % of the height, so an ROI top up to about 0.58 changes nothing in the driving. A lower top (a larger number) also hides the far track. When the top of the ROI is nearer than the look-ahead point (22 cm), the look-ahead is pulled in to 85 % of that distance and a note is printed. A dash cut by the edge of the ROI is not taken for a whole dash. The checks are in `tests/test_roi.py`.

**Race time and laps.** The top right of the window shows:

- the race time;
- the number of laps and the time of the lap being driven;
- the last and best lap times.

The clock starts with `TAB`, or, when driving by hand, when the car first moves. It stops when the race ends. Each new `TAB` race starts again from 0. The real car has no map, so it cannot tell where a lap ends. Press `L` each time it crosses your start line. The same counter is drawn in `overlay.mp4`, and the laps are saved in `laps.csv`.

**Races are saved.** Every race, from `TAB` until autonomous mode ends (`TAB`, an arrow key, `SPACE`, lost video or `ESC`), is saved to `races/<date_time>/`:

| File | Content |
|------|---------|
| `original.mp4` | the camera video |
| `overlay.mp4` | the same with the lane lines and the Wheel % / Speed % sent |
| `commands.csv` | `time, frame, wheel, speed`, one row per camera frame |
| `laps.csv` | `lap, lap_time, total_time`, if laps were counted with `L` |

`--demo` races are not saved (it is not the real car). `races/` is not uploaded to git (videos are large); copy the races you want to keep or hand in.

| Problem | Fix |
|---------|-----|
| Stays on "Searching" | The computer is not on the car's Wi-Fi. Windows may have switched back to your home network. |
| Stays on "Car found, waiting for video" | Windows Firewall is probably blocking the video: allow Python on **public** networks. |
| "UDP port 1234 is busy" | Close the other program that shows the car's video. |

In code: `link = CarLink().start()`, then `frame, number = link.latest()` and `link.drive(wheel, speed)` ([car/link.py](car/link.py)). Wheel and Speed use the same percent scale as the simulator. The protocol is described in [car/protocol.py](car/protocol.py).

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
