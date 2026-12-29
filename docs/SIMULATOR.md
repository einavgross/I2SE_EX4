# FPV RC Car Simulator

A lightweight, real-time 2D-to-FPV simulator for developing and testing the autonomous controller **before** using the real car. It is pure Python (NumPy + OpenCV, with Pygame for the window) and runs at hundreds of frames per second on a normal laptop.

---

## 1. How it works

```
 track map (JSON) ──▶ top-down image of the mat (rendered once)
                                  │
 car pose (x, y, heading) ──▶ homography ──▶ FPV camera frame (320×240, BGR)
        ▲                                            │
        │                                            ▼
  bicycle model  ◀── (wheel %, speed %) ◀──  your controller
```

1. **Track** – a closed centerline (control points in cm) is smoothed into a spline. A white mat is drawn on a darker floor, with a **solid black line on both sides** of the lane. A **dashed black middle line** runs along the lane center for the whole track. It is painted on the mat, so it is in the camera frames, and the autonomous mode follows it.
2. **FPV camera** – the mat is a flat plane, so a low, forward-tilted pinhole camera sees it through a single 3×3 **homography** built from the car's `(x, y, heading)`. One `cv2.warpPerspective` produces the frame. Above the horizon a plain "room wall" backdrop is drawn. A little blur and sensor noise make it look like real FPV video.
3. **Car** – a kinematic **bicycle model** with:
   - a steering servo lag and a motor lag (first-order),
   - a command latency,
   - a speed dead-band (low throttle does not move the car),
   - an optional steering trim.

   No reverse.
4. **Scoring** – the simulator knows the real lane, so it counts **laps**, **lap times** and **off-track events**. These come from ground truth and are only for scoring and training; the controller sees only the image.

---

## 2. Quick start

```bash
pip install -r requirements.txt

python run_sim.py                          # drive it yourself (keyboard / mouse)
python run_sim.py --track oval             # other track map
python run_sim.py --auto                   # start in autonomous mode (TAB toggles)
python run_sim.py --auto --speed 60        # autonomous at 60 % (default 30 %)
python run_sim.py --headless --seconds 60  # autonomous, no window, fast, prints the score
python run_sim.py --record                 # save runs/<date_time>/original.mp4, overlay.mp4, commands.csv
python -m pytest -q                        # tests
```

### Manual driving
The car drives like an RC transmitter: the wheel springs back to center, and the speed stays where you leave it (like cruise control). This makes it easy to test the car's movement and trajectory at a fixed speed.

| Input | Action |
|-------|--------|
| `←` / `→` | Steer. The wheel returns to 50 % when released. |
| `↑` / `↓` | Raise / lower speed. The speed is kept. |
| `0` … `9` | Speed preset: 0 %, 10 %, …, 90 % |
| Mouse | Click or drag the **Wheel** / **Speed** bars. A wheel value set with the mouse stays until you steer with the keys or press `C`. |
| `C` | Center the wheel |
| `SPACE` | Emergency stop on/off |
| `G` | Guide line on/off (only on tracks with `center_line_on_mat: false`) |
| `T` | Clear the trajectory trail |
| `TAB` | Switch between manual and autonomous (lane follower) |
| `R` | Reset to the start |
| `ESC` / `Q` | Quit |

The window shows:
- **Left:** the FPV view, with Wheel % / Speed % (and, in autonomous mode, the yellow followed line).
- **Right:** a top-down map with the car and its **driven path** (green trail).
- **Below the map:** the Wheel / Speed bars, then the live status: laps, lap time, off-track events, lane offset (cm) and velocity.

---

## 3. Python API (for controllers)

```python
from sim import RCSim

sim = RCSim("default")            # track name in sim/tracks/, or a path to a .json map
frame = sim.reset()               # BGR uint8 image, 240×320×3

for _ in range(60 * sim.fps):     # a 60-second race at 30 fps
    wheel, speed = my_controller(frame)        # wheel 0..100 (50 = straight), speed 0..100
    frame, info = sim.step(wheel, speed)

print(info["laps"], info["lap_times"], info["off_track_events"])
```

| Call | Returns |
|------|---------|
| `RCSim(track, car=CarParams(), camera=CameraParams(), fps=30, seed=0)` | the simulator |
| `sim.reset(pose=None)` | first frame. `pose=(x_cm, y_cm, heading_rad)` sets a custom start. |
| `sim.step(wheel, speed, dt=None)` | `(frame, info)`. Advances `dt` seconds (default `1/fps`). |
| `sim.info()` | the current `info` dict |
| `sim.view(guide=True)` | the current FPV frame for display. It adds the dashed line only on tracks with `center_line_on_mat: false`. |
| `sim.render_topdown(width=400, guide=True, trail=True)` | top-down map with the car and its driven path (for display) |

**Commands:**
- `wheel` – 0 = full left, 50 = straight, 100 = full right.
- `speed` – 0 = stop, 100 = full speed.
- Values outside 0–100 are clipped.

**`info` keys:**
- `time`, `frame`, `wheel`, `speed`
- `x`, `y`, `heading`, `velocity_cms`
- `lateral_offset_cm` (+ = right of center), `off_track`, `off_track_events`
- `laps`, `lap_times`, `progress` (laps as a float)

**Timing:**
- `step()` uses a **fixed time step**, so results are repeatable. That is good for training and benchmarks.
- For a live view, pace the loop at `sim.fps` (see `run_sim.py`).

---

## 3a. Autonomous mode (lane follower)

`controller/lane_follower.py` drives the car by following **only the black dashed middle line**, using **only the FPV image** (no simulator ground truth). Turn it on with `TAB` in the window, or start with `--auto`.

**Why only the dashed line?** The two solid edge lines look the same. A controller that also steers by the edges can lock onto the wrong one when the car is off-center, and then follow the edge off the track. The dashed line is the only line made of short, separate dashes, so following it cannot be confused.

**How it works (each frame):**
1. **Bird's-eye view.** The camera homography warps the FPV frame onto the mat, top-down at 3 px per cm. Sizes can now be measured in centimetres.
2. **Dark blobs.** The black paint is thresholded and split into connected blobs.
3. **Dashes only.** Only blobs the size of a dash are kept (1.5–8 cm long, at most 3 cm wide). The solid edge lines are long and run out of the camera's view, so they are dropped. So is the dark floor around the mat.
   - If the car is so far off that no complete dash is visible, dash-sized pieces at the edge of the view are used to steer back.
4. **Chain.** Starting with the dash nearest the car (or the one that continues last frame's line), it links each next dash 2–16 cm further on, in roughly the same direction. This chain is the middle line.
5. **Target.** The point on the chain 28 cm from the car.
6. **PD control.**
   - Wheel = `50 + Kp·angle + Kd·d(angle)/dt`, where `angle` is the angle to the target in degrees (Kp = 1.1, Kd = 0.06).
   - Speed: **30 % by default** (constant). Change it with `--speed`, e.g. `--speed 85`. Above 45 % it slows down to 45 % for large angles or sharp turns ahead.
   - No reverse.
   - If the line is lost, the car **searches** for it (see below).

**On screen (autonomous):**
- the followed middle line as a **yellow line**, with a dot on each dash,
- the look-ahead target as a yellow circle,
- **Wheel / Speed**,
- the search state in orange (`LOST`, `SEARCH: going back`, `SEARCH: limit lines`, `SEARCH: scanning`, `TURNING AROUND`, `SEARCH FAILED - STOPPED`), also shown in the status panel, with an orange circle at the search target.

The recorded `overlay.mp4` shows the same overlay on the camera frame. `commands.csv` logs `time, frame, wheel, speed` for every frame in both modes.

**Searching when the line is lost**

This happens, for example, when you drive off the track by hand and then press `TAB`. The car does not know the map. It uses only what a real car knows: its camera and the commands it sent.

- **Dead reckoning.** From the Wheel/Speed commands actually sent, it estimates how it moved. This happens in manual mode too: the controller watches while you drive. It remembers where it last clearly saw the dashed line, and in which direction it was racing.
- **Short gap (≤ 0.3 s): `LOST`.** It keeps the wheel and slows to 25 %.
- **Then the search, in this order:**
  1. **`SEARCH: going back`.** It drives back to the remembered line, aiming 15 cm further along it in the race direction. If that point is behind, it U-turns at full lock (there is no reverse). A remembered point it reaches without seeing the line is forgotten.
  2. **`SEARCH: limit lines`.** No memory left, but a solid edge line is in view. It drives to the edge line. The dashed line is half a lane further on, so it comes into view.
  3. **`SEARCH: scanning`.** Nothing seen and nothing remembered. It circles at full lock to look all around, drives straight for 1.5 s, and repeats.
- **`TURNING AROUND`.** If it finds the line facing *against* the remembered race direction, it U-turns before following.
- **`SEARCH FAILED - STOPPED`.** If nothing is found within 30 s, it stops (Speed 0) for safety.

| Situation | Back on the line | Afterwards |
|-----------|------------------|------------|
| Driven off by hand (23–76 cm off the track, even off the mat), then `TAB` | within 8 s (10 test cases) | same race direction, no off-track events |
| Fresh start, no memory: placed in the infield, beside the track, on the floor, in a mat corner | within 6 s (10 test cases) | follows the line in the direction it happens to find. With no memory it cannot know the race direction. |

**Search settings** (constructor arguments):
- `search_speed=25`
- `hold_s=0.3`
- `search_timeout_s=30`
- `scan_straight_s=1.5`
- `car=CarParams()`: the nominal car model used for dead reckoning. Set it to the real car's measured values.

**Results (60 s):**

| Track | Speed | Start | Laps | Lap time | Off-track events |
|-------|-------|-------|------|----------|------------------|
| default | 30 % (default) | on the line | 3 | 16.3 s | 0 |
| oval | 30 % (default) | on the line | 4 | 14.9 s | 0 |
| default | `--speed 85` | on the line, or 8 cm right / 8 cm left / 6 cm right + 15° | 10 | 5.7 s | 0 |
| oval | `--speed 85` | same starts | 12 | 4.8 s | 0 |

- **Pushed off the track:** in the window, driving the car manually far to the right and then pressing `TAB` brings it back onto the dashed line with no off-track events.
- **Different car settings:** it also stays on track with a 0.1 s command delay plus a 3° steering bias.
- **Speed:** about 3 ms per frame on a laptop.

**Tuning:** every number above is a constructor argument, for example:

```python
LaneFollower(sim.camera.p, kp=1.1, kd=0.06, max_speed=30, min_speed=30, lookahead_cm=28)
```

For the real car, pass `CameraParams` with the measured camera height, tilt and field of view.

---

## 4. Track maps

A track is one JSON file in `sim/tracks/`. Copy one and edit it. Only `centerline` is required; every other key has a default.

```json
{
  "name": "oval",
  "mat_size_cm": [200, 120],
  "floor_margin_cm": 60,
  "lane_width_cm": 24,
  "line_width_cm": 1.5,
  "px_per_cm": 6,
  "start_index": 0,
  "centerline": [[50, 20], [150, 20], [180, 60], [150, 100], [50, 100], [20, 60]]
}
```

| Key | Meaning |
|-----|---------|
| `centerline` | Control points of the lane center, in cm from the mat's top-left corner (x right, y down). The curve is closed and smoothed automatically. **Point order = driving direction.** |
| `mat_size_cm` | White mat `[width, height]` |
| `floor_margin_cm` | Dark floor visible around the mat |
| `lane_width_cm` | Distance between the two solid black lines |
| `line_width_cm` | Width of the black lines |
| `px_per_cm` | Map resolution. Higher is sharper but slower. |
| `start_index` | Where the car starts along the centerline (one sample per 0.5 cm) |
| `mat_color`, `floor_color`, `line_color` | BGR colors |
| `guide_color`, `guide_width_cm`, `guide_dash_cm` | The dashed middle line (default: black, 1 cm wide, `[4, 4]` = 4 cm dash, 4 cm gap) |
| `center_line_on_mat` | `true` (default): the dashed middle line is painted on the mat, and the autonomous mode follows it. `false`: it is a display-only guide (`G` toggles it), and the autonomous mode has no line to follow. |

**Tip:** keep every curve's radius larger than half the lane width. If you don't, the inner line folds over itself.

---

## 5. Matching the real car

All the physical constants are in two dataclasses. Tune them so that simulator video and behaviour match the real FPV footage.

```python
from sim import RCSim, CarParams, CameraParams

sim = RCSim("default",
            car=CarParams(max_speed_cms=150, latency_s=0.1, steer_trim_deg=2),
            camera=CameraParams(height_cm=7, pitch_deg=18, hfov_deg=110))
```

| `CameraParams` | Default | | `CarParams` | Default |
|---|---|---|---|---|
| `width × height` | 320 × 240 | | `wheelbase_cm` | 6 |
| `hfov_deg` | 100 | | `max_steer_deg` | 30 |
| `height_cm` | 8 | | `max_speed_cms` | 120 |
| `pitch_deg` | 20 | | `speed_deadband` (%) | 10 |
| `forward_cm` | 6 | | `tau_speed_s` / `tau_steer_s` | 0.25 / 0.05 |
| `blur` | 3 | | `latency_s` | 0.05 |
| `noise_std` | 2 | | `steer_trim_deg` | 0 |

These defaults are first estimates. Calibrate them against the real car:
- Camera: measure the lens height and tilt, and compare a still from the real video with the same pose in the simulator.
- Car: measure top speed, turning circle and response delay.

---

## 6. Files

```
sim/
  track.py        track map loading, spline centerline, top-down rendering, lane queries
  car.py          kinematic bicycle model + actuator lag / latency / dead-band
  camera.py       homography FPV camera
  simulator.py    RCSim – the API above, lap counting, off-track detection
  tracks/         default.json, oval.json
controller/
  lane_follower.py  autonomous lane follower (image only) + yellow overlay drawing
run_sim.py        manual driving demo + autonomous runner (window, headless, recording)
run_video.py      lane center + required controls on a real FPV video (overlay video + CSV) - see README 4.6
controller/ego_motion.py  measures the car's real Wheel % and Speed % from video (visual odometry)
tests/test_sim.py
```

**Limitations (on purpose, to keep it simple):**
- Flat mat only; no lens distortion, shadows or 3D objects.
- No tyre slip.
- The backdrop above the horizon is a plain gradient.
