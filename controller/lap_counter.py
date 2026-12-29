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

Checked on all recorded races (2026-12-29), which added:
  - a start picture that is blocked (a hand in front of the camera) is taken again;
  - the view at the last lap is a start picture too: people around the track move;
  - a weak match waits longer for a better one: it was taken 0.8 s before the real start;
  - after the first lap only turning the same way counts: a car that had turned round got a lap;
  - a car that stood still was probably carried, and that turning is not driving: such a lap
    needs the view (or one more full circle).
"""
import math

import cv2
import numpy as np

LAP_DEG = 410.0        # net turning of one lap, as the TurnMeter shows it
ENOUGH_DEG = 300.0     # look for the start only after turning this much since the last lap
MISSED_DEG = 250.0     # this far past a full lap: the view was missed, count by turning
SAME, SURE = 0.65, 0.90   # view match: may be the start / certainly is
FIRST = 0.75           # on the first lap a weaker match also waits for the turning to confirm it
NEAR = 0.5             # position: within this part of the track's size from the start
SHORTEST = 0.75        # of the shortest lap so far
CONFIRM_S = 0.4        # the best match is the start once nothing better came for this long...
WEAK_CONFIRM_S = 1.2   # ...or for this long if it is not a sure one
CLEAR_S = 0.6          # in this first time the start picture is taken again if the view...
BLOCKED = 0.5          # ...matches it less than this although the car turned less than...
CLEAR_DEG = 10.0       # ...this: something was in front of the camera
CARRIED_S = 1.0        # stood still this long in a lap: probably carried by hand
SIZE = (80, 20)


class LapCounter:
    def __init__(self):
        self.reset()

    def reset(self):
        """A new race: the start is where the car is when it begins to drive."""
        self.start_view = None
        self.last_view = None               # the start as it looked at the last lap
        self.way = 0                        # the way round: +1 right, -1 left, 0 not known yet
        self.net = 0.0                      # degrees turned since the last lap (+ = right)
        self.laps = []                      # driving time of each lap, s
        self._begin(None)

    def _begin(self, now):
        self._t0, self._driven, self._stood = now, 0.0, 0.0
        self._x = self._y = self._heading = self._size = 0.0
        self._best = None                   # (match, time, net, driven, position, view)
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
            if (not self.laps and self._driven <= CLEAR_S and abs(self.net) < CLEAR_DEG
                    and self._match(view) < BLOCKED):
                self.start_view = view
        else:
            self._stood += dt
        net = self.net * self.way if self.way else abs(self.net)
        if net < ENOUGH_DEG and self._best is None:
            return None
        if self._full is None and net >= LAP_DEG:
            self._full = (0.0, now, self.net, self._driven, 1.0, None)
        match = self._match_start(view)
        if match >= SAME and (self._best is None or match > self._best[0]):
            where = math.hypot(self._x, self._y) / max(self._size, 1e-6)
            self._best = (match, now, self.net, self._driven, where, view)
        elif self._best is not None and now - self._best[1] >= (
                CONFIRM_S if self._best[0] >= SURE else WEAK_CONFIRM_S):
            best, self._best = self._best, None
            if self._is_start(best):
                return self._lap(best)
            if not self.laps and (self._maybe is None or best[0] > self._maybe[0]):
                self._maybe = best
        carried = self._stood >= CARRIED_S and self._maybe is None
        if net >= LAP_DEG + MISSED_DEG + (LAP_DEG if carried else 0.0):   # passed it unseen
            return self._lap(self._maybe or self._full)
        return None

    def finish(self):
        """The race ends: the time of a lap done but not yet confirmed, or None."""
        best, self._best = self._best, None
        return self._lap(best) if best is not None and self._is_start(best) else None

    def _is_start(self, best):
        match, _, _, driven, where, _ = best
        if match >= SURE:
            return True
        if self.laps:
            return driven >= SHORTEST * min(self.laps)
        return match >= FIRST and where <= NEAR

    def _lap(self, at):
        match, when, net, driven, _, view = at
        if match >= SAME and view is not None:
            self.last_view = view
        self.way = self.way or (1 if net > 0 else -1)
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
        self.start_view, self.last_view, self.net = None, None, 0.0   # the next picture is the start
        self._begin(now)

    @staticmethod
    def _view(picture):
        top, bottom = int(0.022 * picture.shape[0]), int(0.478 * picture.shape[0])
        small = cv2.resize(picture[top:bottom], SIZE, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small.astype(np.float32), (3, 3), 0)

    def _match_start(self, view):
        """Best match with the pictures of the start: the first one and the last lap's."""
        match = self._match(view)
        return match if self.last_view is None else max(match, self._match(view, self.last_view))

    def _match(self, view, start=None, shift=10):
        """Correlation with a start view, the best over small sideways shifts (heading)."""
        start = self.start_view if start is None else start
        best, n = -1.0, SIZE[0]
        for k in range(-shift, shift + 1):
            a = start[:, max(0, k):n + min(0, k)]
            b = view[:, max(0, -k):n + min(0, -k)]
            a, b = a - a.mean(), b - b.mean()
            best = max(best, float((a * b).sum() / math.sqrt(float((a * a).sum() * (b * b).sum()) + 1e-6)))
        return best
