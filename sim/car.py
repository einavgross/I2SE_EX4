"""Kinematic RC car (bicycle model) driven by Wheel % and Speed % commands.

Wheel: 0 = full left, 50 = straight, 100 = full right.
Speed: 0 = stop, 100 = full forward. No reverse.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class CarParams:
    wheelbase_cm: float = 6.0
    max_steer_deg: float = 30.0     # front wheel angle at Wheel = 0 / 100
    max_speed_cms: float = 120.0    # speed at Speed = 100 %
    speed_deadband: float = 10.0    # Speed % below which the motor does not move the car
    tau_speed_s: float = 0.25       # motor response (first-order lag)
    tau_steer_s: float = 0.05       # servo response (first-order lag)
    latency_s: float = 0.05         # delay between sending a command and the car reacting
    steer_trim_deg: float = 0.0     # mechanical bias (real cars rarely drive perfectly straight)


class Car:
    def __init__(self, params=None):
        self.p = params or CarParams()
        self.reset(0.0, 0.0, 0.0)

    def reset(self, x, y, heading):
        self.x, self.y, self.heading = x, y, heading  # rear-axle center, radians
        self.v = 0.0          # cm/s
        self.steer = 0.0      # radians, + = right
        self.t = 0.0
        self._queue = deque()
        self._active = (50.0, 0.0)

    def command_targets(self, wheel, speed):
        """Map (wheel %, speed %) to (steer angle rad, speed cm/s)."""
        p = self.p
        wheel = float(np.clip(wheel, 0, 100))
        speed = float(np.clip(speed, 0, 100))
        steer = np.radians((wheel - 50) / 50 * p.max_steer_deg + p.steer_trim_deg)
        if speed < p.speed_deadband:
            v = 0.0
        else:
            v = (speed - p.speed_deadband) / (100 - p.speed_deadband) * p.max_speed_cms
        return steer, v

    def step(self, wheel, speed, dt, substeps=4):
        """Queue the command (applied after latency) and advance the car by dt seconds."""
        p = self.p
        self._queue.append((self.t + p.latency_s, (wheel, speed)))
        h = dt / substeps
        for _ in range(substeps):
            while self._queue and self._queue[0][0] <= self.t + 1e-9:
                self._active = self._queue.popleft()[1]
            steer_t, v_t = self.command_targets(*self._active)
            self.steer += (steer_t - self.steer) * min(1.0, h / max(p.tau_steer_s, 1e-6))
            self.v += (v_t - self.v) * min(1.0, h / max(p.tau_speed_s, 1e-6))
            # Bicycle model. With y pointing down, a right turn increases heading.
            self.x += self.v * np.cos(self.heading) * h
            self.y += self.v * np.sin(self.heading) * h
            self.heading += self.v / p.wheelbase_cm * np.tan(self.steer) * h
            self.t += h
        self.heading = (self.heading + np.pi) % (2 * np.pi) - np.pi
