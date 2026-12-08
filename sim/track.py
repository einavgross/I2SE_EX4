"""Track maps: load a JSON map, build a smooth closed centerline, render the top-down mat.

World units are centimetres. The world frame matches image coordinates:
x points right, y points down (as seen from above), origin = top-left of the mat.
"""
import json
from pathlib import Path

import cv2
import numpy as np

TRACKS_DIR = Path(__file__).parent / "tracks"

DEFAULTS = {
    "name": "unnamed",
    "mat_size_cm": [200, 150],     # white mat (width, height)
    "floor_margin_cm": 60,         # dark floor visible around the mat
    "lane_width_cm": 22,           # distance between the two black lines
    "line_width_cm": 1.5,
    "dash_cm": [6, 6],             # dashed line: [dash length, gap]
    "solid_side": "left",          # side of the solid line, relative to driving direction
    "px_per_cm": 6,                # resolution of the rendered top-down map
    "mat_color": [235, 235, 230],  # BGR
    "floor_color": [70, 75, 80],   # BGR
    "line_color": [25, 25, 25],    # BGR
    "start_index": 0,              # start pose = this centerline sample
    # Dashed guide line along the lane center (a visual aid, drawn only in views
    # that ask for it; controller frames stay clean).
    "guide_color": [215, 140, 35], # BGR (blue)
    "guide_width_cm": 1.0,
    "guide_dash_cm": [4, 4],
}


def _catmull_rom_closed(points, samples_per_seg=60):
    """Smooth closed curve through all control points."""
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    t = np.linspace(0, 1, samples_per_seg, endpoint=False)[:, None]
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t
                          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.vstack(out)


def _resample(curve, step_cm):
    """Resample a closed polyline at an even arc-length spacing."""
    closed = np.vstack([curve, curve[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    s_new = np.arange(0, total, step_cm)
    x = np.interp(s_new, s, closed[:, 0])
    y = np.interp(s_new, s, closed[:, 1])
    return np.stack([x, y], axis=1), total


class Track:
    """A closed single-lane track: solid black line on one side, dashed on the other."""

    def __init__(self, cfg):
        self.cfg = {**DEFAULTS, **cfg}
        c = self.cfg
        self.name = c["name"]
        self.lane_width = float(c["lane_width_cm"])
        self.ppcm = float(c["px_per_cm"])
        self.margin = float(c["floor_margin_cm"])

        # Centerline: evenly spaced samples (0.5 cm apart), in mat coordinates.
        raw = _catmull_rom_closed(c["centerline"])
        self.center, self.length = _resample(raw, 0.5)
        # Shift into world coordinates (mat starts after the floor margin).
        self.center = self.center + self.margin

        nxt = np.roll(self.center, -1, axis=0)
        prv = np.roll(self.center, 1, axis=0)
        tangent = nxt - prv
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        self.tangent = tangent
        # Right-hand normal (x right, y down): heading (cos, sin) -> right (-sin, cos).
        self.right = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)

        mw, mh = c["mat_size_cm"]
        self.world_size = (mw + 2 * self.margin, mh + 2 * self.margin)
        self.image, self.guide_image = self._render()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, name_or_path="default"):
        """Load by name (file in sim/tracks/) or by path to a .json file."""
        p = Path(name_or_path)
        if not p.suffix:
            p = TRACKS_DIR / f"{name_or_path}.json"
        with open(p, encoding="utf-8") as f:
            return cls(json.load(f))

    # ---------------------------------------------------------------- rendering
    def _render(self):
        c, s = self.cfg, self.ppcm
        w, h = int(self.world_size[0] * s), int(self.world_size[1] * s)
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = c["floor_color"]
        m0 = int(self.margin * s)
        mw, mh = c["mat_size_cm"]
        cv2.rectangle(img, (m0, m0), (m0 + int(mw * s), m0 + int(mh * s)), c["mat_color"], -1)

        half = self.lane_width / 2
        sign = -1 if c["solid_side"] == "left" else 1
        solid = self.center + sign * half * self.right
        dashed = self.center - sign * half * self.right
        color = tuple(int(v) for v in c["line_color"])
        cv2.polylines(img, [self._to_px(solid)], True, color, self._thick(c["line_width_cm"]),
                      cv2.LINE_AA, self.SHIFT)
        self._draw_dashed(img, dashed, c["dash_cm"], color, c["line_width_cm"])

        guide = img.copy()
        self._draw_dashed(guide, self.center, c["guide_dash_cm"],
                          tuple(int(v) for v in c["guide_color"]), c["guide_width_cm"])
        # Light blur: anti-aliases far-away ground in the FPV view.
        return cv2.GaussianBlur(img, (3, 3), 0), cv2.GaussianBlur(guide, (3, 3), 0)

    SHIFT = 4  # sub-pixel precision bits for cv2 drawing

    def _to_px(self, pts):
        return np.round(pts * self.ppcm * (1 << self.SHIFT)).astype(np.int32)

    def _thick(self, width_cm):
        return max(1, int(round(width_cm * self.ppcm)))

    def _draw_dashed(self, img, pts, dash_cm, color, width_cm):
        """Dashed closed line along pts (samples 0.5 cm apart)."""
        dash_len, gap = dash_cm
        idx = np.arange(len(pts))
        on = (idx * 0.5) % (dash_len + gap) < dash_len
        # Split into contiguous "on" runs and draw each as an open polyline.
        runs, cur = [], []
        for i in idx:
            if on[i]:
                cur.append(pts[i])
            elif cur:
                runs.append(np.array(cur)); cur = []
        if cur:
            runs.append(np.array(cur))
        cv2.polylines(img, [self._to_px(r) for r in runs if len(r) > 1], False, color,
                      self._thick(width_cm), cv2.LINE_AA, self.SHIFT)

    # -------------------------------------------------------------------- query
    def start_pose(self):
        i = int(self.cfg["start_index"]) % len(self.center)
        x, y = self.center[i]
        tx, ty = self.tangent[i]
        return float(x), float(y), float(np.arctan2(ty, tx))

    def locate(self, x, y):
        """Nearest centerline sample -> (index, signed lateral offset in cm, + = right)."""
        d = self.center - (x, y)
        i = int(np.argmin(np.einsum("ij,ij->i", d, d)))
        offset = float(np.dot((x, y) - self.center[i], self.right[i]))
        return i, offset
