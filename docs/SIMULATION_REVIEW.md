# Short Technical Review: Simulators for an Autonomous FPV RC Car

**Question:** which simulator should we use to develop the lane follower before (and next to) driving the real car?

**Answer:** we built our own small one, in Python. The Donkey Car simulator was the best ready-made option.

---

## 1. What we need

The criteria come from the assignment and from our [SRS](SRS.md) (FR-22 to FR-25):

| Criterion | Why it matters |
|---|---|
| **FPV camera** | The real camera sits about 6 cm above the mat and looks forward. The simulated picture must look like that, or the lane detection will not carry over to the real car. |
| **Control from Python** | Our code must send **Wheel** and **Speed** on every frame, with no human in the loop. |
| **Similar car behaviour** | Front-wheel steering like a real car, with the same delay and turning circle. |
| **Our own track** | We must be able to draw the class track: its colours, line widths and dashes. The track may change. |
| **Simple (KISS)** | Any student can install and run it on an ordinary laptop, with Windows, macOS or Linux. |

---

## 2. The candidates

| Simulator | Technology and licence | Strengths for this project | Weaknesses | Fit |
|---|---|---|---|---|
| **Donkey Car Simulator** | Unity. Python wrapper `gym-donkeycar` (MIT), simulator source `sdsandbox` (BSD-style). They talk over TCP. | Made for small RC cars with a front camera. Continuous steering and throttle. Good documentation and a large community. | Track look, colours and light must be changed in Unity to resemble our mat. A separate program to install. | **Very high** |
| **Gym-Duckietown** | Python and OpenGL. Duckietown's own terms of use. | Light. Made for lane following with a front camera. Can vary light, textures and camera at random. | The robot steers by driving two wheels at different speeds, not by turning front wheels like our car. | **High** for lane detection, lower for control |
| **AWS DeepRacer** (community SimApp) | ROS and Gazebo in Docker. Apache 2.0. | A 1/18 scale race car with a front camera, and detailed physics. Tracks can be built freely. | Heavy to install and to learn (Docker, ROS, Gazebo). Made for reinforcement learning. Against KISS. | **Medium** |
| **Our own 2D-to-FPV simulator** | Python, NumPy, OpenCV, Pygame. Part of this repository (Apache 2.0). | Full control of the track, the camera and the car model. Same Wheel / Speed interface as the real car. Installs with the project. | We have to write the perspective view and the car model ourselves. Simple graphics. | **Very high** |

---

## 3. What we chose, and why

On paper there were two good options:

1. **Donkey Car Simulator** if we wanted a ready 3D world and could accept a different-looking track.
2. **Our own simulator** if the real track had a look of its own that had to be matched.

The second case turned out to be ours. The track is hand-drawn: black dashes and solid black lines on a pink mat, seen from about 6 cm above it. The whole method depends on how those dashes look from there. So we built our own simulator ([sim/](../sim/), described in [SIMULATOR.md](SIMULATOR.md)):

- **Track:** a small JSON file with the lane centre in cm. Changing the track means changing a few numbers.
- **Camera:** the top-down track image is turned into the camera's view with one perspective transform (homography), plus blur and noise.
- **Car:** a bicycle model with steering and motor lag, a command delay, a speed dead band and steering trim.
- **Score:** it counts laps and off-track events by itself, which the benchmark uses.

---

## 4. Did the choice work?

**What it gave us**
- The same lane follower code runs in the simulator and on the real car; only its settings differ.
- Every change can be tested on four tracks in about 3 minutes ([benchmark_sim.py](../benchmark_sim.py)).
- It could be tuned to the real car. In the race of 2026-12-24 22:36 we measured that the car reacts about 0.2 s late, turns 4.2°/s for each 1 % of wheel on straights, and drives straight at 42.5 % wheel instead of 50 %. With slightly more speed or delay than measured, the simulator zigzagged on straights as the real car did, and the fix found there worked on the real car.

**What it does not show**
- It draws clean lines. Glare, worn dashes, shadows and blurred Wi-Fi video come only from the real car, and most of our real failures came from those. So we also replay recorded races ([benchmark_races.py](../benchmark_races.py)); see [TESTING.md](TESTING.md).
- It has no wheel slip, no battery that runs down, and no other objects.

**When we would choose differently:** for training a neural network with many different-looking scenes, the Donkey Car simulator or Gym-Duckietown would be the better start.

---

## 5. Sources

- Donkey Car simulator: [documentation](https://docs.donkeycar.com/guide/deep_learning/simulator/), [gym-donkeycar](https://github.com/tawnkramer/gym-donkeycar), [sdsandbox](https://github.com/tawnkramer/sdsandbox)
- Gym-Duckietown: [repository](https://github.com/duckietown/gym-duckietown)
- AWS DeepRacer: [community SimApp](https://github.com/aws-deepracer-community/deepracer-simapp), [AWS FAQ](https://aws.amazon.com/deepracer/faqs/)