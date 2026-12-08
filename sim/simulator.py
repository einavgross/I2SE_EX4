"""RCSim: the one class a controller talks to.

    sim = RCSim("default")
    frame = sim.reset()
    while True:
        wheel, speed = my_controller(frame)
        frame, info = sim.step(wheel, speed)
"""
import cv2
import numpy as np

from .camera import CameraParams, FPVCamera
from .car import Car, CarParams
from .track import Track


class RCSim:
    def __init__(self, track="default", car=None, camera=None, fps=30, seed=0):
        """track: name in sim/tracks/, path to a .json map, or a Track object."""
        self.track = track if isinstance(track, Track) else Track.load(track)
        self.car = Car(car or CarParams())
        self.camera = FPVCamera(camera or CameraParams(),
                                floor_color=self.track.cfg["floor_color"], seed=seed)
        self.fps = fps
        self.dt = 1.0 / fps
        self.reset()

    # ------------------------------------------------------------------- core API
    def reset(self, pose=None):
        """Put the car at the start (or at pose=(x, y, heading)); return the first frame."""
        x, y, h = pose if pose is not None else self.track.start_pose()
        # The pose is the rear axle; place it half a wheelbase behind the given point.
        wb = self.car.p.wheelbase_cm
        self.car.reset(x - wb / 2 * np.cos(h), y - wb / 2 * np.sin(h), h)
        self.frame_idx = 0
        self.last_cmd = (50.0, 0.0)
        idx, _ = self.track.locate(*self._probe())
        self._last_idx = idx
        self._progress = 0          # centerline samples travelled (forward = +)
        self.laps = 0
        self.lap_times = []
        self._lap_start = 0.0
        self.off_track_events = 0
        self._was_off = False
        self.trail = [self._probe()]    # driven path (cm), for the top-down view
        self.frame = self._render()
        return self.frame

    def step(self, wheel, speed, dt=None):
        """Apply (wheel %, speed %) for one frame. Returns (frame, info)."""
        wheel = float(np.clip(wheel, 0, 100))
        speed = float(np.clip(speed, 0, 100))
        self.last_cmd = (wheel, speed)
        self.car.step(wheel, speed, dt or self.dt)
        self.frame_idx += 1
        self._update_progress()
        self.trail.append(self._probe())
        if len(self.trail) > 5000:
            del self.trail[:1000]
        self.frame = self._render()
        return self.frame, self.info()

    def view(self, guide=True):
        """FPV frame for display. guide=True adds the dashed center guide line.
        (Controllers should use the clean frame returned by reset()/step().)"""
        if not guide:
            return self.frame
        c = self.car
        return self.camera.render(self.track.guide_image, c.x, c.y, c.heading, self.track.ppcm)

    def info(self):
        """Ground truth for logging, scoring and training (a controller should not need it)."""
        c = self.car
        _, offset = self.track.locate(*self._probe())
        off = abs(offset) > self.track.lane_width / 2
        return {
            "time": c.t,
            "frame": self.frame_idx,
            "wheel": self.last_cmd[0],
            "speed": self.last_cmd[1],
            "x": c.x, "y": c.y, "heading": c.heading,
            "velocity_cms": c.v,
            "lateral_offset_cm": offset,
            "off_track": off,
            "off_track_events": self.off_track_events,
            "laps": self.laps,
            "lap_times": list(self.lap_times),
            "progress": self._progress / len(self.track.center),
        }

    # ------------------------------------------------------------------ internals
    def _probe(self):
        """Point used for lane checks: the middle of the car (between the axles)."""
        c = self.car
        wb = c.p.wheelbase_cm / 2
        return c.x + wb * np.cos(c.heading), c.y + wb * np.sin(c.heading)

    def _update_progress(self):
        n = len(self.track.center)
        idx, offset = self.track.locate(*self._probe())
        d = (idx - self._last_idx + n // 2) % n - n // 2   # wrap to [-n/2, n/2)
        self._progress += d
        self._last_idx = idx
        if self._progress >= (self.laps + 1) * n:
            self.laps += 1
            self.lap_times.append(self.car.t - self._lap_start)
            self._lap_start = self.car.t
        off = abs(offset) > self.track.lane_width / 2
        if off and not self._was_off:
            self.off_track_events += 1
        self._was_off = off

    def _render(self):
        c = self.car
        return self.camera.render(self.track.image, c.x, c.y, c.heading, self.track.ppcm)

    # ---------------------------------------------------------------- debug view
    def render_topdown(self, width=400, guide=True, trail=True):
        """Top-down map with the car (and its driven path) drawn on it. Display only."""
        t, c = self.track, self.car
        key = (width, guide)
        if getattr(self, "_mini_key", None) != key:      # cache the small map
            src = t.guide_image if guide else t.image
            k = width / src.shape[1]
            self._mini = cv2.resize(src, (width, int(src.shape[0] * k)),
                                    interpolation=cv2.INTER_AREA)
            self._mini_key = key
        img = self._mini.copy()
        s = t.ppcm * width / t.image.shape[1]            # pixels per cm on the small map
        if trail and len(self.trail) > 1:
            pts = np.round(np.array(self.trail) * s * 16).astype(np.int32)
            cv2.polylines(img, [pts], False, (40, 160, 40), 1, cv2.LINE_AA, 4)
        L, W = 9.0, 4.5  # body size in cm
        ch, sh = np.cos(c.heading), np.sin(c.heading)
        cx, cy = self._probe()
        corners = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
        rot = np.array([[ch, -sh], [sh, ch]])
        pts = (corners @ rot.T + (cx, cy)) * s
        cv2.fillPoly(img, [np.round(pts).astype(np.int32)], (40, 60, 220), cv2.LINE_AA)
        tip = np.array([cx + L / 2 * ch, cy + L / 2 * sh]) * s
        cv2.circle(img, tuple(tip.astype(int)), max(2, int(1.5 * s)), (0, 200, 255), -1)
        return img
