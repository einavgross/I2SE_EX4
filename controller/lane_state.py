"""Step 3: a small Kalman filter over where the dashed line is, relative to the car.

State x = [e_y, e_psi], both taken where the camera sees the line well, station_cm ahead
of the rear axle (not at the axle itself: a line seen at a steep angle, extended back
to the axle, gives a meaningless offset):
    e_y   - the line's sideways position there (cm, + = right of the car)
    e_psi - the line's heading there, relative to the car (deg, + = turning right)

Predicted from the car's own motion (the steering and speed sent) and the line's last
seen curvature; corrected by each measurement of the fitted line. While the line is not
seen, only the prediction runs, with a larger process noise, so the covariance P grows:
trace(P) says how unsure the held estimate has become.
"""
import math

import numpy as np

DEG = math.pi / 180.0
STATION_CM = 12.0


def measure_line(path, station_cm=STATION_CM, heading_cm=6.0, curve_cm=20.0, kappa_max=1 / 8.0):
    """(e_y, e_psi in deg, kappa in 1/cm) of a line given as points (fwd, right), near ->
    far: where it crosses fwd = station_cm (a short straight extension back if it starts
    further), its heading there (over heading_cm along it), and its mean signed curvature
    (heading change per cm over curve_cm). None if too short."""
    if path is None or len(path) < 2:
        return None
    pts = np.asarray(path, float)
    seg = np.diff(pts, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    keep = L > 1e-6
    pts = np.vstack([pts[:1], pts[1:][keep]])
    seg, L = seg[keep], L[keep]
    if len(L) == 0 or L.sum() < 2.0:
        return None
    s = np.concatenate([[0.0], np.cumsum(L)])
    cross = np.flatnonzero((pts[:-1, 0] - station_cm) * (pts[1:, 0] - station_cm) <= 0)
    if pts[0, 0] >= station_cm or len(cross) == 0:      # starts beyond: extend back
        u = seg[0] / L[0]
        t = (pts[0, 0] - station_cm) / u[0] if u[0] > 1e-3 else 0.0
        t = min(t, 2 * station_cm)
        p0, s0 = pts[0] - t * u, 0.0
    else:
        i = int(cross[0])
        f = (station_cm - pts[i, 0]) / (pts[i + 1, 0] - pts[i, 0]) if pts[i + 1, 0] != pts[i, 0] else 0.0
        p0, s0 = pts[i] + f * seg[i], s[i] + f * L[i]

    def at(sq):                                         # point at arc length sq
        sq = float(np.clip(sq, 0.0, s[-1]))
        j = min(int(np.searchsorted(s, sq, side="right")) - 1, len(L) - 1)
        return pts[j] + (sq - s[j]) / L[j] * seg[j]

    d = at(s0 + heading_cm) - (p0 if s0 == 0.0 else at(max(s0 - heading_cm / 2, 0.0)))
    if np.hypot(*d) < 1e-6:
        d = seg[0]
    psi = math.atan2(d[1], d[0])
    s_end = min(s0 + curve_cm, s[-1])
    kappa = 0.0
    if s_end - s0 >= 6.0 and len(L) >= 2:
        a1, a2 = at(s0), at(s0 + 3.0)
        b1, b2 = at(s_end - 3.0), at(s_end)
        h1 = math.atan2(*(a2 - a1)[::-1])
        h2 = math.atan2(*(b2 - b1)[::-1])
        dh = (h2 - h1 + math.pi) % (2 * math.pi) - math.pi
        kappa = dh / max(s_end - s0 - 3.0, 1.0)
    return float(p0[1]), math.degrees(psi), float(np.clip(kappa, -kappa_max, kappa_max))


class LaneKalman:
    """Constant-curvature line model, linear in (e_y, e_psi)."""

    def __init__(self, q=(5.0, 100.0), q_lost=(20.0, 150.0), r=(2.0, 25.0), gate=16.0,
                 station_cm=STATION_CM):
        self.q = np.diag(q)                  # process noise while the line is seen, per s
        self.q_lost = np.diag(q_lost)        # ... while it is not (cm^2/s, deg^2/s)
        self.r = np.diag(r)                  # measurement noise (cm^2, deg^2)
        self.gate = gate                     # a measurement further than this (squared
        self.station = station_cm            # sigmas) from the estimate is not believed
        self.reset()

    def reset(self):
        self.x = None                        # no estimate yet
        self.P = None
        self.kappa = 0.0                     # the line's last seen curvature (1/cm)
        self.rejected = 0                    # measurements in a row outside the gate

    @property
    def trace(self):
        return math.inf if self.P is None else float(np.trace(self.P))

    def predict(self, v_cms, yaw_rate_deg, dt, lost):
        """The car drove v for dt while turning at yaw_rate (deg/s, + = right)."""
        if self.x is None:
            return
        # Driving on moves the line's crossing by v dt tan(e_psi); turning the car swings
        # the station sideways (yaw * station) and turns the line the other way.
        F = np.array([[1.0, v_cms * dt * DEG], [0.0, 1.0]])
        u = np.array([-yaw_rate_deg * DEG * dt * self.station,
                      (math.degrees(v_cms * self.kappa) - yaw_rate_deg) * dt])
        self.x = F @ self.x + u
        self.P = F @ self.P @ F.T + (self.q_lost if lost else self.q) * dt

    def seen(self):
        """The line is in view but could not be measured (seen almost across the car): the
        estimate is kept, and its uncertainty goes back to that of one measurement."""
        if self.P is not None:
            self.P = np.minimum(self.P, self.r)

    def update(self, z, r_scale=1.0):
        """Correct with a measurement (e_y, e_psi[, kappa]) of the line. One far outside
        the estimate is ignored (False), unless that keeps happening: then the estimate
        was wrong, and it starts again from the measurement."""
        z = np.asarray(z, float)
        R = self.r * r_scale
        outside = False
        if self.x is not None:
            y = z[:2] - self.x
            outside = float(y @ np.linalg.solve(self.P + R, y)) > self.gate
            if outside and self.rejected < 2:
                self.rejected += 1
                return False
        restart = outside                    # outside the gate 3 times: the estimate was wrong
        self.rejected = 0
        if len(z) > 2:
            self.kappa = float(z[2])
        if self.x is None or restart:        # first sighting: take it as it is
            self.x, self.P = z[:2].copy(), R.copy()
            return True
        K = self.P @ np.linalg.inv(self.P + R)
        self.x = self.x + K @ (z[:2] - self.x)
        self.P = (np.eye(2) - K) @ self.P
        return True

    def line(self, lookahead_cm, step_cm=2.0):
        """The held line as points (fwd, right), from the station to past the look-ahead."""
        e_y, e_psi = self.x
        s = np.arange(0.0, lookahead_cm + 8.0 + step_cm, step_cm)
        h = math.radians(e_psi) + self.kappa * s
        # Integrate the heading along the arc (exact enough for these short distances).
        fwd = self.station + np.concatenate([[0.0], np.cumsum(np.cos(h[:-1]) * step_cm)])
        right = e_y + np.concatenate([[0.0], np.cumsum(np.sin(h[:-1]) * step_cm)])
        return np.column_stack([fwd, right])
