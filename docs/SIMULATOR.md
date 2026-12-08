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

1. **Track** – a closed centerline (control points in cm) is smoothed into a spline. A white mat is drawn on a darker floor, with a **solid black line** on one side of the lane and a **dashed black line** on the other, like the classroom track. A **dashed blue guide line** runs along the lane center for the whole track. It is a visual aid for driving and checking trajectories, and it is drawn only in the display view, never in the frames a controller gets.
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
python run_sim.py --auto                   # start with the baseline autonomous controller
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
| `G` | Guide line on/off |
| `T` | Clear the trajectory trail |
| `TAB` | Switch between manual and the autonomous baseline |
| `R` | Reset to the start |
| `ESC` / `Q` | Quit |

The window shows:
- **Left:** the FPV view, with the dashed guide line and Wheel % / Speed %.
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
| `sim.view(guide=True)` | the current FPV frame with the dashed guide line (for display only) |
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

**Baseline controller:**
- `controller/lane_follower.py` is a simple image-only lane follower (row scan with a PD steering law).
- It shows how to plug a controller in. `LaneFollower.annotate()` can draw the lane center it detects.
- In the simulator it does about 7 laps per minute on `default` and 9 on `oval`, with no off-track events.
- It is a starting point, not the final racer.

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
  "dash_cm": [6, 6],
  "solid_side": "right",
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
| `lane_width_cm` | Distance between the two black lines |
| `solid_side` | `"left"` or `"right"`: the side of the solid line, relative to the driving direction |
| `dash_cm` | Dashed line `[dash, gap]` |
| `px_per_cm` | Map resolution. Higher is sharper but slower. |
| `start_index` | Where the car starts along the centerline (one sample per 0.5 cm) |
| `mat_color`, `floor_color`, `line_color` | BGR colors |
| `guide_color`, `guide_width_cm`, `guide_dash_cm` | The dashed center guide line (default: blue, 1 cm wide, `[4, 4]`) |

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
  lane_follower.py  baseline image-only controller + overlay drawing
run_sim.py        manual driving demo + autonomous runner (window, headless, recording)
tests/test_sim.py
```

**Limitations (on purpose, to keep it simple):**
- Flat mat only; no lens distortion, shadows or 3D objects.
- No tyre slip.
- The backdrop above the horizon is a plain gradient.
