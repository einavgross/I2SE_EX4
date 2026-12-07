# Software Requirements Specification (SRS)
## The Amazing Race – Real-time Autonomous Control of a Mini FPV RC Car

| | |
|---|---|
| **Project** | I2SE_EX4 – The Amazing Race |
| **Document** | Software Requirements Specification |
| **Version** | 1.0 |
| **Date** | 2026-12-07 |
| **Status** | Draft |

---

## 1. Introduction

### 1.1 Purpose
This document specifies the requirements for a system that drives a mini FPV RC car autonomously around a printed track, using only the car's camera video. It is the reference for design, implementation, testing and the final demo.

### 1.2 Scope
The system receives FPV video (live from the car, recorded, or from a simulation), detects the lane, computes steering (**Wheel**) and throttle (**Speed**) commands in real time, sends them to the car (or simulation), and records everything. The goal is the maximum number of laps in 1 minute without leaving the lane. The minimum to pass is one full lap in under 1 minute.

Out of scope: reverse, obstacles, other cars, hardware changes, non-track environments.

### 1.3 Definitions
| Term | Meaning |
|------|---------|
| **FPV** | First-Person View – the camera mounted on the car, looking forward. |
| **Lane** | The driving area between the track's boundary lines in which the car must stay. |
| **Lane center** | The middle line of the lane, computed from the detected lane boundaries. |
| **Wheel** | Steering command, 0–100 %: 0 = full left, 50 = straight, 100 = full right. |
| **Speed** | Throttle command, 0–100 %: 0 = stop, 100 = max forward. No reverse. |
| **Overlay** | The video with the lane center drawn in yellow and the Wheel/Speed values printed on it. |
| **Lap** | One full circuit of the track, from the start line back to it. |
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
2. **Perception** – finds the lane and its center line in each frame.
3. **Controller** – turns the lane center into Wheel and Speed.
4. **Actuation** – sends commands to the RC car or to the simulation.
5. **User interface** – a smartphone web app, plus recording of videos and CSV logs.

### 2.2 Users
| User | Needs |
|------|-------|
| **Student / operator** (any faculty, not only CS) | Install easily, press Start, watch the car race, get the recordings. |
| **Developer** (team member) | Tune the controller, run the sim and benchmarks, add tests. |
| **Course staff / evaluator** | See the live demo, check the recordings, CSV logs and documents. |

### 2.3 Operating environment
- A laptop/PC running the control software (Windows/macOS/Linux).
- A smartphone with a modern web browser on the same network.
- The mini FPV RC car supplied by the course, and its video/control link.
- The printed track mat used in class (layout may change).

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
- **A4** – The car starts on the track, inside the lane, facing the driving direction.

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
| FR-3 | For each frame the system shall detect the lane boundaries of the track. | M |
| FR-4 | For each frame the system shall compute the lane center line. | M |
| FR-5 | The system shall keep working when a boundary is partly hidden or missing (e.g. estimate it from the other side or from previous frames). | S |
| FR-6 | The system shall report a confidence value and detect "lane lost". | S |
| FR-7 | The system shall work on track layouts other than the one used for development. | S |

### 3.3 Control
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-8 | For each frame the system shall compute a **Wheel** command in the range 0–100 % (50 % = straight). | M |
| FR-9 | For each frame the system shall compute a **Speed** command in the range 0–100 % (no reverse). | M |
| FR-10 | The controller shall slow down in curves and speed up on straights. | S |
| FR-11 | If the lane is lost, the controller shall reduce speed or stop safely. | M |
| FR-12 | Controller parameters (gains, max speed, etc.) shall be set in one simple configuration file. | M |

### 3.4 Actuation
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-13 | The system shall send Wheel/Speed commands to the physical RC car with no human input. | M |
| FR-14 | The system shall send the same commands to the simulation through the same interface. | M |
| FR-15 | An emergency stop shall be available (web app button and keyboard key). | M |

### 3.5 Overlay and recording
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-16 | The system shall draw the lane center in **yellow** on each frame. | M |
| FR-17 | The system shall print the current **Wheel %** and **Speed %** on each frame. | M |
| FR-18 | For every run the system shall save the **original video**. | M |
| FR-19 | For every run the system shall save the **overlay video**. | M |
| FR-20 | For every run the system shall save a **CSV** with the columns `time, frame, wheel, speed`, one row per original video frame. | M |
| FR-21 | Each run's files shall be saved in their own folder, named by date and time. | S |

### 3.6 Simulation
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-22 | The project shall include an FPV car simulation (found or built) whose camera view looks as close as possible to the real FPV video. | M |
| FR-23 | The simulation's car dynamics (steering response, speed, delay) shall be tuned to match the real RC car. | M |
| FR-24 | The simulation shall count laps and detect off-track events automatically. | S |
| FR-25 | The simulation shall allow different track layouts. | S |

### 3.7 Training and benchmark
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-26 | The system shall provide a training/tuning mechanism for the controller (e.g. parameter search in the sim). | M |
| FR-27 | The system shall provide a benchmark that scores a controller in the sim by: laps in 60 s, off-track events, and mean distance from lane center. | M |
| FR-28 | The system shall provide an offline benchmark on recorded real FPV videos (e.g. lane-center detection accuracy against labelled frames). | S |

### 3.8 Smartphone web app
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-29 | The system shall provide a web page usable from a smartphone browser, with no app install. | M |
| FR-30 | The web app shall have **Start** and **Stop** buttons. | M |
| FR-31 | The web app shall show the live overlay video and the current Wheel/Speed. | S |
| FR-32 | The web app shall show a 60-second race timer and the lap count. | C |
| FR-33 | The web app shall let the user choose the source (car / sim / video file). | C |

---

## 4. Non-Functional Requirements

| ID | Category | Requirement | Priority |
|----|----------|-------------|----------|
| NFR-1 | Performance | End-to-end delay (frame received → command sent) ≤ 100 ms. | M |
| NFR-2 | Performance | Processing rate ≥ 20 frames per second on a regular laptop. | M |
| NFR-3 | Reliability | Complete at least one full lap in under 60 s with no off-track, in 4 of 5 attempts on the class track. | M |
| NFR-4 | Safety | If video or connection is lost for more than 0.5 s, the car shall stop (Speed = 0). | M |
| NFR-5 | Usability | A non-CS student can install and start a run in ≤ 15 minutes by following the README. | M |
| NFR-6 | Usability | One command starts the system (e.g. `python run.py`). | S |
| NFR-7 | Portability | Runs on Windows, macOS and Linux. | S |
| NFR-8 | Maintainability | Perception, controller, actuation and UI are separate modules with clear interfaces. | M |
| NFR-9 | Traceability | Every run is fully recorded (FR-18 – FR-20). | M |
| NFR-10 | Testability | Core logic (lane detection, controller) runs without the car, on recorded video or the sim. | M |

---

## 5. External Interfaces

### 5.1 User interface
- Smartphone web page (FR-29 – FR-33).
- Optional desktop preview window with the overlay.

### 5.2 Hardware interface
- FPV camera video stream from the RC car.
- Command link to the RC car (per the course's starting point).

### 5.3 Software interfaces
- **Video source interface** – `get_frame() → image, timestamp` (same for car, file and sim).
- **Car interface** – `send(wheel, speed)` (same for real car and sim).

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

**Run folder:**
```
runs/<YYYY-MM-DD_HH-MM-SS>/
    original.mp4
    overlay.mp4
    commands.csv
```

---

## 6. Verification (acceptance criteria)

| Requirement(s) | How it is verified |
|----------------|--------------------|
| FR-3, FR-4, FR-16, FR-17 | Run on the course FPV videos; the yellow center line and Wheel/Speed text are visible and sensible on every frame. |
| FR-8 – FR-11 | Unit tests on the controller with synthetic lane positions; sim runs. |
| FR-18 – FR-21 | After a run, check that the run folder holds both videos and a CSV with one row per frame. |
| FR-22 – FR-25 | Side-by-side comparison of sim and real FPV frames; sim lap counter test. |
| FR-26 – FR-28 | Benchmark script reports laps / off-track / center error. |
| FR-29 – FR-31 | Open the web app on a phone; start and stop a run. |
| NFR-1, NFR-2 | Timing measurements logged during runs. |
| NFR-3 | 5 timed attempts on the class track. |
| NFR-4 | Unplug video / command link during a test run; the car must stop. |
| NFR-5 | A student from outside the team follows the README from scratch. |

The detailed testing strategy will be in a separate document.

---

## 7. Traceability to the Assignment

| Assignment item | Covered by |
|-----------------|------------|
| Real-time middle line + Wheel/Speed overlay on FPV video | FR-3, FR-4, FR-16, FR-17 |
| Simulation close to the physical video and car | FR-22 – FR-25 |
| Control loop in simulation | FR-8 – FR-14 |
| No human in the loop | FR-13, C1 |
| Training mechanism & benchmark (sim + real video) | FR-26 – FR-28 |
| Record original video, overlay video, CSV `<time, frame, wheel, speed>` | FR-18 – FR-20 |
| Max laps in 1 min / pass = 1 lap < 1 min | NFR-3, FR-10 |
| Simple smartphone web app, KISS | FR-29 – FR-33, NFR-5, NFR-6 |
| Track may change | FR-7, FR-25 |
