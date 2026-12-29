# Software Requirements Specification (SRS)
## The Amazing Race – Real-time Autonomous Control of a Mini FPV RC Car

| | |
|---|---|
| **Project** | I2SE_EX4 – The Amazing Race |
| **Document** | Software Requirements Specification |
| **Version** | 1.1 – updated to match the delivered system (section 8 lists the changes) |
| **Date** | 2026-12-29 |
| **Status** | Final |

---

## 1. Introduction

### 1.1 Purpose
This document specifies the requirements for a system that drives a mini FPV RC car autonomously around a track, using only the car's camera video. It is the reference for design, implementation, testing and the final demo.

### 1.2 Scope
The system receives FPV video (live from the car, recorded, or from a simulation), detects the lane, computes steering (**Wheel**) and throttle (**Speed**) commands in real time, sends them to the car (or simulation), and records everything. The goal is the maximum number of laps in 1 minute without leaving the lane. The minimum to pass is one full lap in under 1 minute.

Out of scope: autonomous reverse, obstacles, other cars, hardware changes, non-track environments, and tracks in other colours than ours (black lines on a pink mat for racing, on a light mat for recorded videos).

### 1.3 Definitions
| Term | Meaning |
|------|---------|
| **FPV** | First-Person View – the camera mounted on the car, looking forward. |
| **Lane** | The driving area between the two solid boundary lines, about 18 cm wide, in which the car must stay. |
| **Lane center** | The middle line of the lane. It is drawn on the track as a dashed line; when the dashes are not seen, it is computed from the boundaries. |
| **Wheel** | Steering command, 0–100 %: 0 = full left, 50 = straight, 100 = full right. |
| **Speed** | Throttle command, 0–100 %: 0 = stop, 100 = max forward. No reverse in autonomous mode. |
| **Required controls** | The Wheel and Speed our controller asks for in a given picture. |
| **Measured controls** | The Wheel and Speed of the car in a recorded video, estimated from the moving floor. |
| **Overlay** | The video with the lane center drawn in yellow and the Wheel/Speed values printed on it. |
| **Lap** | One full circuit of the track, until the car is back where the race began. No start line is needed. |
| **Off-track** | Any moment when the car leaves its lane. |
| **Sim** | The simulation environment used for development and testing. |
| **KISS** | "Keep It Simple, Stupid" – usable by non-CS students. |

### 1.4 References
- Course assignment: *Ex4 – The Amazing Race: Real-time Autonomous Control of RC cars* (I2SE).
- Course FPV video samples and the provided "starting point" for car control.

---

## 2. Overall Description

### 2.1 Product perspective
A standalone system made of five parts:

1. **Video source** – live car camera, recorded video file, or simulation.
2. **Perception** – evens out the light, then finds the dashed middle line and the lane boundaries in each frame.
3. **Controller** – turns the lane center into Wheel and Speed.
4. **Actuation** – sends commands to the RC car or to the simulation.
5. **User interface** – a window on the computer with the live view and keyboard control, plus recording of videos and CSV logs.

### 2.2 Users
| User | Needs |
|------|-------|
| **Student / operator** (any faculty, not only CS) | Install easily, press Start, watch the car race, get the recordings. |
| **Developer** (team member) | Tune the controller, run the sim and benchmarks, add tests. |
| **Course staff / evaluator** | See the live demo, check the recordings, CSV logs and documents. |

### 2.3 Operating environment
- A laptop/PC with Python 3.9 or newer. Developed and tested on Windows.
- The mini FPV RC car supplied by the course, and its Wi-Fi video/control link (the camera delivers 17–20 pictures a second).
- A hand-drawn track: a pink mat with black solid boundaries and a black dashed middle line. The layout may change.

### 2.4 Constraints
- **C1** – No human in the loop while racing.
- **C2** – Must run in real time on a regular student laptop.
- **C3** – Must be simple to install and run (KISS).
- **C4** – Must use the course-provided car and its control interface.
- **C5** – Must actually work in the live class demo.

### 2.5 Assumptions and dependencies
- **A1** – The FPV video stream can be received on the computer with low delay.
- **A2** – The car accepts steering and throttle commands from the computer (per the course's starting point).
- **A3** – Track lines are visible to the camera under classroom lighting.
- **A4** – The track has the colours of section 2.3.
- **A5** – The car starts on the track, inside the lane, facing the driving direction.

---

## 3. Functional Requirements

Priority: **M** = Must, **S** = Should, **C** = Could.

### 3.1 Video input
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-1 | The system shall read video from three sources: the live car camera, a recorded video file, and the simulation. | M |
| FR-2 | The system shall process frames at the source frame rate, or drop old frames so that it always works on the newest one. | M |

### 3.2 Perception (lane detection)
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-3 | For each frame the system shall detect the dashed middle line and the lane boundaries of the track. | M |
| FR-4 | For each frame the system shall compute the lane center line, from the dashes, or from the boundaries while no dashes are seen. | M |
| FR-5 | The system shall keep working when part of the lines is hidden or missing: from the boundaries, from the line seen just before, or by finishing a turn it has already started. | S |
| FR-6 | The system shall estimate how sure it is of the line, and detect and show "LOST" with the reason. | S |
| FR-7 | The system shall work on track layouts other than the one used for development, in the same colours. | S |
| FR-29 | The system shall even out uneven light, shadows and glare before looking for the line, without changing the camera's settings. It can be switched off (key `F`, `--no-filter`). | S |

### 3.3 Control
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-8 | For each frame the system shall compute a **Wheel** command in the range 0–100 % (50 % = straight). | M |
| FR-9 | For each frame the system shall compute a **Speed** command in the range 0–100 % (no reverse). | M |
| FR-10 | The controller shall slow down in curves (to not less than 80 % of the speed limit) and speed up on straights. | S |
| FR-11 | If the line is lost, the controller shall drive at the lower speed, and stop when it is no longer sure where the line is or when the car is off the mat. | M |
| FR-12 | The controller's settings shall be set and explained in one file (`controller/tuning.py`); the camera and track settings are at the top of `run_car.py`. | M |

### 3.4 Actuation
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-13 | The system shall send Wheel/Speed commands to the physical RC car with no human input. | M |
| FR-14 | The same controller shall drive the simulation, with the same Wheel/Speed commands. | M |
| FR-15 | An emergency stop shall be available (`SPACE`), and any arrow key shall take back control. | M |

### 3.5 Overlay and recording
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-16 | The system shall draw the lane center in **yellow** on each frame. | M |
| FR-17 | The system shall print **Wheel %** and **Speed %** on each frame: the commands sent to the car, or, for a recorded video, the controls our controller requires. | M |
| FR-18 | For every autonomous race and every processed video the system shall save the **original video**. | M |
| FR-19 | For every autonomous race and every processed video the system shall save the **overlay video**. | M |
| FR-20 | For every autonomous race and every processed video the system shall save a **CSV** with the columns `time, frame, wheel, speed`, one row per original video frame, with the controls of FR-17. | M |
| FR-21 | Each run's files shall be saved in their own folder, named by date and time. | S |
| FR-30 | The system shall show the race time, and count and time the laps by itself, without a start line. A lap can also be marked by hand (key `L`). | S |
| FR-31 | For a recorded video, the system shall also save the measured controls of the car in it, in a separate file. | C |

### 3.6 Simulation
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-22 | The project shall include an FPV car simulation (built by us) whose camera view is like the real FPV video: the same low camera, lane, dashes and colours. | M |
| FR-23 | The simulation's car dynamics (steering, speed, delay) shall be adjustable, and the benchmark shall use values close to the real car. | M |
| FR-24 | The simulation shall count laps and detect off-track events automatically. | S |
| FR-25 | The simulation shall allow different track layouts. | S |

### 3.7 Training and benchmark
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-26 | The project shall define a tuning mechanism for the controller: change one setting (`--set`, `--compare`), score it with both benchmarks, and keep it only if it helps. The tuning is done by hand. | M |
| FR-27 | The system shall provide a benchmark that scores a controller in the sim by: laps in 60 s, off-track events, and mean distance from lane center. | M |
| FR-28 | The system shall provide an offline benchmark on the recorded real races: how often the line is lost, how often the car is stopped, how smooth the steering is, and how two versions differ. | S |

---

## 4. Non-Functional Requirements

| ID | Category | Requirement | Priority |
|----|----------|-------------|----------|
| NFR-1 | Performance | Computing time from a received frame to its command ≤ 100 ms. | M |
| NFR-2 | Performance | Processing at least as fast as the real camera delivers (17–20 frames per second) on a regular laptop. | M |
| NFR-3 | Reliability | Complete at least one full lap in under 60 s on our tracks, at a speed limit of 20 %, with nobody steering. | M |
| NFR-4 | Safety | The car shall stop if it gets no new command for 0.3 s, and if no picture arrives for 1.5 s. | M |
| NFR-5 | Usability | A non-CS student can install and start a run in ≤ 15 minutes by following the README. | M |
| NFR-6 | Usability | One command starts each part: `python run_car.py`, `python run_sim.py` or `python run_video.py <video>`. | S |
| NFR-7 | Portability | Uses only Python libraries that exist for Windows, macOS and Linux. | S |
| NFR-8 | Maintainability | Perception, controller, actuation and UI are separate modules with clear interfaces. | M |
| NFR-9 | Traceability | Every autonomous race is fully recorded (FR-18 – FR-20). | M |
| NFR-10 | Testability | Core logic (lane detection, controller) runs without the car, on recorded video or the sim. | M |

---

## 5. External Interfaces

### 5.1 User interface
- Desktop window with the live overlay, the commands, the race time and the laps, controlled with the keyboard.

### 5.2 Hardware interface
- FPV camera video stream from the RC car.
- Command link to the RC car over its Wi-Fi (per the course's starting point).

### 5.3 Software interfaces
- **Controller** – `controller(frame) → wheel, speed` (the same for car, recorded video and sim).
- **Real car** – `CarLink.latest() → frame, number` and `CarLink.drive(wheel, speed)` ([car/link.py](../car/link.py)).
- **Simulation** – `RCSim.step(wheel, speed) → frame, info` ([sim/simulator.py](../sim/simulator.py)).

### 5.4 Data formats
**CSV log** – one row per original video frame:
```
time,frame,wheel,speed
0.000,0,50,0
0.033,1,52,40
0.067,2,55,60
```
- `time` – seconds since the start of the run.
- `frame` – frame index in the original video.
- `wheel` – 0–100 (%), 50 = straight.
- `speed` – 0–100 (%).
- For a race these are the commands sent to the car; for a recorded video, the required controls.

**Folders:**
```
races/<YYYY-MM-DD_HH-MM-SS>/            a race with the real car
    original.mp4   overlay.mp4   commands.csv
    laps.csv                            lap, lap_time, total_time (if laps were driven)
runs/<video>_<YYYY-MM-DD_HH-MM-SS>/     a recorded video (run_video.py)
    original.mp4   overlay_<video>.mp4   commands.csv
    measured.csv                        what the car in the video really did
runs/<YYYY-MM-DD_HH-MM-SS>/             the simulator (run_sim.py --record)
    original.mp4   overlay.mp4   commands.csv
```

---

## 6. Verification (acceptance criteria)

| Requirement(s) | How it is verified | Result |
|----------------|--------------------|--------|
| FR-1, FR-2 | Automatic tests; races, recorded videos and simulator runs. | Done |
| FR-3, FR-4, FR-16, FR-17, FR-31 | `run_video.py` on the course FPV videos: yellow center line and required Wheel/Speed on the frames; automatic tests. | Done. The lane center is found in 92 % and 97 % of the frames of the two videos we use. |
| FR-5 – FR-12, FR-29 | Automatic tests, simulator runs, replays of recorded races. | Done. Very sharp corners (radius under about 10–14 cm) can still fail. |
| FR-13 – FR-15 | Automatic tests with a pretend car; races with the real car. | Done |
| FR-18 – FR-21 | Automatic tests; the folders of the recorded races. | Done |
| FR-22 – FR-25 | Automatic tests; comparison with the real video ([SIMULATOR.md](SIMULATOR.md)). | Done |
| FR-26 – FR-28 | `benchmark_sim.py`, `benchmark_races.py` ([TESTING.md](TESTING.md)). | Done: 19 of 24 simulator runs pass, 11 of 12 at race speed. |
| FR-30 | The counter was run on all 79 recorded races and compared with the video. | Correct in all our good races. In four early races, where the car left the track or cut across lanes, one lap each is doubtful. |
| NFR-1, NFR-2 | Timing on a laptop. | Done: about 20 ms per picture. |
| NFR-3 | The recorded races ([results](../README.md#5-results)). | Done: eight races with 3–12 laps each, 10–18 s per lap when the car did not stop. Whether a wheel touched a line was not measured. |
| NFR-4 | Automatic test with a pretend car (no command); the program's own limit (no picture). | Done. The stop without a picture has no automatic test. |
| NFR-5 | A student from outside the team follows the README from scratch. | Not tested |
| NFR-6, NFR-9 | Used in every race. | Done |
| NFR-7 | Run on each system. | Tested on Windows only |
| NFR-8, NFR-10 | Separate folders `controller/`, `car/`, `sim/`; the tests run without the car. | Done |

The detailed testing strategy is in [TESTING.md](TESTING.md).

---

## 7. Traceability to the Assignment

| Assignment item | Covered by |
|-----------------|------------|
| Real-time middle line + Wheel/Speed overlay on FPV video | FR-3, FR-4, FR-16, FR-17, FR-20 |
| Simulation close to the physical video and car | FR-22 – FR-25 |
| Control loop in simulation | FR-8 – FR-14 |
| No human in the loop | FR-13, C1 |
| Training mechanism & benchmark (sim + real video) | FR-26 – FR-28 |
| Record original video, overlay video, CSV `<time, frame, wheel, speed>` | FR-18 – FR-20 |
| Max laps in 1 min / pass = 1 lap < 1 min | NFR-3, FR-10 |
| Usable by any student, KISS | NFR-5, NFR-6 |
| Track may change | FR-7, FR-25 |

---

## 8. Changes from version 1.0

| Item | Before | Now |
|---|---|---|
| Track | any printed track | black lines on a light mat; for racing, a pink mat |
| FR-17, FR-20 | "current" Wheel and Speed | the commands sent, or the required controls for a recorded video |
| FR-26 | for example an automatic parameter search | tuning by hand with two benchmarks |
| FR-28 | for example accuracy against labelled frames | line lost, stops, smoothness and a comparison of versions on real races |
| FR-29 – FR-31 | – | light filter, automatic laps, measured controls |
| NFR-1 | end-to-end delay | computing time (the delay of the video link is not included) |
| NFR-2 | at least 20 frames per second | as fast as the real camera (17–20) |
| NFR-3 | 4 of 5 attempts on the class track, never off-track | a full lap in under 60 s on our tracks, shown by the recorded races |
| NFR-4 | stop after 0.5 s without video or connection | 0.3 s without a command, 1.5 s without a picture |
