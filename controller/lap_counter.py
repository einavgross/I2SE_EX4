"""Counts laps without a start line: a lap is done when the car is back where the race began.

Where it began is recognised from the picture of the room above the floor, as it looked in
the race's first moment. Three signs together (measured on nine recorded races):
  - turning: around a closed track the car turns one full circle more to one side. The
    TurnMeter shows it as ~410 deg (the lens stretches it), the same on every lap;
  - the view: the room looks as it did at the start (0.73-0.99 there; a look-alike place half
    way round the track reached 0.86);
  - not a look-alike: on the first lap the estimated position must be near the start, or the
    view match excellent; later laps must also be about as long as the ones before.
If the view is blocked, the lap is counted by the turning alone.
"""
import math

import cv2
import numpy as np

LAP_DEG = 410.0        # net turning of one lap, as the TurnMeter shows it
ENOUGH_DEG = 300.0     # look for the start only after turning this much since the last lap
MISSED_DEG = 250.0     # this far past a full lap: the view was missed, count by turning
SAME, SURE = 0.65, 0.90   # view match: may be the start / certainly is
NEAR = 0.5             # position: within this part of the track's size from the start
SHORTEST = 0.75        # of the shortest lap so far
CONFIRM_S = 0.4        # the best match is the start once nothing better came for this long
SIZE = (80, 20)


class LapCounter:
    def __init__(self):
        self.reset()

    def reset(self):
        """A new race: the start is where the car is when it begins to drive."""
        self.start_view = None
        self.net = 0.0                      # degrees turned since the last lap (+ = right)
        self.laps = []                      # driving time of each lap, s
        self._begin(None)

    def _begin(self, now):
        self._t0, self._driven = now, 0.0
        self._x = self._y = self._heading = self._size = 0.0
        self._best = None                   # (match, time, net, driven, position) of the best view
        self._maybe = None                  # a likely start on the first lap, not yet sure
        self._full = None                   # when the turning made a full lap (time, net, driven)

    def update(self, picture, turned, speed, dt, now):
        """Every frame. picture: the TurnMeter's current one; turned: deg since the last frame
        (None if not measured). Returns the time the car passed the start, or None."""
        if speed <= 0 and self.start_view is None:
            return None                     # not driving yet
        view = self._view(picture)
        if self.start_view is None:
            self.start_view, self._t0 = view, now
            return None
        turned = turned or 0.0
        self.net += turned
        self._heading += math.radians(turned * 360.0 / LAP_DEG)
        if speed > 0:
            self._driven += dt
            step = max(speed - 10.0, 0.0) * dt          # any unit: only compared with itself
            self._x += step * math.cos(self._heading)
            self._y += step * math.sin(self._heading)
            self._size = max(self._size, math.hypot(self._x, self._y))
        if abs(self.net) < ENOUGH_DEG:
            return None
        if self._full is None and abs(self.net) >= LAP_DEG:
            self._full = (0.0, now, self.net, self._driven, 1.0)
        match = self._match(view)
        if match >= SAME and (self._best is None or match > self._best[0]):
            where = math.hypot(self._x, self._y) / max(self._size, 1e-6)
            self._best = (match, now, self.net, self._driven, where)
        elif self._best is not None and now - self._best[1] >= CONFIRM_S:
            best, self._best = self._best, None
            if self._is_start(best):
                return self._lap(best)
            if not self.laps and (self._maybe is None or best[0] > self._maybe[0]):
                self._maybe = best
        if abs(self.net) >= LAP_DEG + MISSED_DEG:       # went past it without knowing
            return self._lap(self._maybe or self._full)
        return None

    def _is_start(self, best):
        match, _, _, driven, where = best
        if match >= SURE:
            return True
        if self.laps:
            return driven >= SHORTEST * min(self.laps)
        return where <= NEAR

    def _lap(self, at):
        _, when, net, driven, _ = at
        self.laps.append(driven)
        since = self._driven - driven
        self.net -= net                     # what was turned after passing the start
        heading = math.radians(self.net * 360.0 / LAP_DEG)
        self._begin(when)
        self._driven, self._heading = since, heading
        return when

    def here(self, now):
        """The driver says: the start line is here (key L)."""
        self.laps.append(self._driven)
        self.start_view, self.net = None, 0.0           # the next picture is the start
        self._begin(now)

    @staticmethod
    def _view(picture):
        top, bottom = int(0.022 * picture.shape[0]), int(0.478 * picture.shape[0])
        small = cv2.resize(picture[top:bottom], SIZE, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small.astype(np.float32), (3, 3), 0)

    def _match(self, view, shift=10):
        """Correlation with the start view, the best over small sideways shifts (heading)."""
        best, n = -1.0, SIZE[0]
        for k in range(-shift, shift + 1):
            a = self.start_view[:, max(0, k):n + min(0, k)]
            b = view[:, max(0, -k):n + min(0, -k)]
            a, b = a - a.mean(), b - b.mean()
            best = max(best, float((a * b).sum() / math.sqrt(float((a * a).sum() * (b * b).sum()) + 1e-6)))
        return best
