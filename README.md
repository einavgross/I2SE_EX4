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
| 4 | Simulation (chosen / built) | TBD |
| 5 | Control-loop framework | TBD |
| 6 | Video overlay tool (lane center + Wheel/Speed) | TBD |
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

## 4. Project Roadmap
- [x] Create repository, define problem and scope (README)
- [x] SRS document
- [ ] Technical review of related simulations
- [ ] Find / construct the simulation
- [ ] Control-loop framework in simulation
- [ ] Overlay on real RC car video (lane center + Wheel + Speed)
- [ ] Training mechanism & benchmark
- [ ] Testing strategy
- [ ] Races with full recordings (video, overlay video, CSV)
- [ ] Class demo
- [ ] Results summary

---

## License
Apache License 2.0 – see [LICENSE](LICENSE).
