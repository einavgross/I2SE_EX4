"""A gentle software filter that evens out the light before the lane is looked for.

It changes nothing in the camera, and not the recorded videos. It works on the lane
follower's region of interest: the ground it reads (9-50 cm ahead), as the small top-down
view in which dashes, lines and the pink mat are looked for. That makes it cheap (~1 ms).
Two steps:

1. Uneven light and shadows. How bright the mat is around each place is measured on the mat
   only (not the black lines, not the floor), and each place is brought to the brightness of
   the middle of the mat: STRENGTH of the way, and never by more than GAIN. Blue, green and
   red are multiplied by the same number, so hue and saturation stay what they are.
2. Thin glare. Lamps mirrored in a black line cut it with thin bright streaks. A streak
   narrower than ~STREAK_CM is brought down to its surroundings. The gaps between dashes are
   3 cm and more, and stay.

Switch it with LaneFollower.light_filter (controller/tuning.py PERCEPTION), or in run_car.py
with key F or --no-filter. Compare it on recordings with compare_filter.py.
"""
import cv2
import numpy as np

STRENGTH = 0.8            # part of the unevenness that is corrected
GAIN = (0.75, 1.4)        # never darker / brighter than this
LIGHT_CM = 5.0            # light is measured over about this distance (Gaussian sigma)
STREAK_CM = 1.0
STREAK_TOL = 12           # brightness steps (of 255) a thin streak may stand out


class LightFilter:
    def __init__(self, px_per_cm, visible, mat_hsv=None):
        """visible: which points of the top-down view the camera sees; mat_hsv: the mat's
        colour, as LaneFollower's (None: everything counts as mat)."""
        self.visible, self.mat_hsv = visible, mat_hsv
        self.sigma = LIGHT_CM * px_per_cm / 2           # on the half-size copy
        k = int(round(STREAK_CM * px_per_cm)) | 1
        self.streak = cv2.getStructuringElement(cv2.MORPH_RECT, (max(k, 3), 1))

    def apply(self, view):
        """The filtered copy of the top-down BGR view."""
        flat = cv2.morphologyEx(view, cv2.MORPH_OPEN, self.streak)
        view = cv2.min(view, cv2.add(flat, (STREAK_TOL, STREAK_TOL, STREAK_TOL, 0)))
        gain = self.gain(view)
        return view if gain is None else cv2.multiply(view, cv2.merge([gain] * 3), dtype=cv2.CV_8U)

    def gain(self, view):
        """What each point is multiplied with (float32), None if hardly any mat is in view."""
        h, w = view.shape[:2]
        light = view.max(axis=2).astype(np.float32)     # V of HSV: how bright the mat is
        mat = (self.visible & self._mat(view) & (light > 40)).astype(np.float32)
        if mat.sum() < 0.05 * self.visible.sum():
            return None
        middle = float(np.median(light[mat > 0]))
        half = (w // 2, h // 2)
        amount = cv2.resize(mat, half, interpolation=cv2.INTER_AREA)
        total = cv2.resize(light * mat, half, interpolation=cv2.INTER_AREA)
        amount = cv2.GaussianBlur(amount, (0, 0), self.sigma)
        total = cv2.GaussianBlur(total, (0, 0), self.sigma)
        # Far from any mat (floor) nothing is known about the light: no change there.
        around = (total + 0.05 * middle) / (amount + 0.05)
        gain = np.clip(np.power(middle / np.maximum(around, 1.0), STRENGTH), *GAIN)
        return cv2.resize(gain.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    def _mat(self, view):
        if self.mat_hsv is None:
            return np.ones(view.shape[:2], bool)
        hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
        hues, s_min, _ = self.mat_hsv
        hue = np.zeros(view.shape[:2], bool)
        for lo, hi in hues:
            hue |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
        return hue & (hsv[..., 1] >= 0.8 * s_min)       # a bit looser: also under glare
