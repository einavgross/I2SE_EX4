"""Sharp corners on a second track (race 2026-12-23 19:48): only 2-3 dashes of the line are
seen, ending before the look-ahead, while the line runs off to the side."""
import math

import numpy as np

from controller.tuning import CONTROL, PERCEPTION
from run_car import real_lane_follower

FPS = 20


def _ctl():
    ctl = real_lane_follower(640, 360, FPS)
    ctl.dt = 1 / FPS
    ctl.max_speed, ctl.min_speed = 20, 16
    ctl.log_events = False
    return ctl


def test_setting_is_live():
    assert CONTROL["extend_short_line"] is True
    assert _ctl().extend_short_line


def test_short_line_is_continued_to_the_look_ahead():
    ctl = _ctl()
    short = np.array([[15.0, -6.0], [18.0, 1.0]])       # the 2 dashes of the race, at 9.03 s
    ext = ctl._extended(short)
    assert len(ext) == 3 and abs(math.hypot(*ext[-1]) - ctl.lookahead) < 1e-6
    d = ext[-1] - short[-1]                              # straight on, along the last stretch
    u = short[1] - short[0]
    assert abs(d[0] * u[1] - d[1] * u[0]) < 1e-6 and d @ u > 0
    fwd, right = ctl._lookahead_point(ext)
    assert math.degrees(math.atan2(right, fwd)) > 15    # the aim stays out to the right
    fwd, right = ctl._lookahead_point(short)
    assert math.degrees(math.atan2(right, fwd)) < 5     # before: almost straight ahead


def test_long_or_backward_lines_are_unchanged():
    ctl = _ctl()
    long = np.column_stack([np.arange(10.0, 40.0, 3.0), np.zeros(10)])
    assert ctl._extended(long) is long                   # reaches the look-ahead already
    back = np.array([[18.0, 0.0], [15.0, 6.0]])          # runs back toward the car
    assert ctl._extended(back) is back
    one = np.array([[18.0, 0.0]])
    assert ctl._extended(one) is one


def test_short_line_keeps_the_wheel_turned():
    """The same short line, followed for a few frames: the wheel stays turned right
    instead of straightening (77 -> 52 % in the race)."""
    wheels = {}
    for extend in (False, True):
        ctl = _ctl()
        ctl.extend_short_line = extend
        ctl.wheel = 77.0
        for _ in range(6):
            ctl.path = ctl.path_dashes = np.array([[15.0, -6.0], [18.0, 1.0]])
            ctl.state = "FOLLOW"
            ctl._follow()
        wheels[extend] = ctl.wheel
    assert wheels[True] > 70 and wheels[True] > wheels[False] + 10


# ---------------------------------------------------------------- line memory
CORNER = np.array([[18.0, 1.0], [22.0, 1.0], [29.0, 3.0], [35.0, 10.0], [38.0, 19.0], [39.0, 23.0]])
STUB = np.array([[16.0, -3.0], [20.0, -3.0]])           # race 20:01 at 6.55 s: only this is seen


def _seen(ctl, line, frames=1):
    """Frames on which the follower saw this line (the car does not move: speed 0)."""
    ctl.last_cmd = (50.0, 0.0)
    for _ in range(frames):
        ctl._mem_age += ctl.dt
        ctl.path = ctl.path_dashes = line
        ctl.state = "FOLLOW"
        ctl._follow()


def test_line_memory_settings_are_live():
    assert CONTROL["line_memory_s"] == 0.5
    assert _ctl().line_memory == 0.5


def test_a_corner_seen_ahead_is_remembered_and_steers_when_only_a_stub_is_left():
    ctl = _ctl()
    _seen(ctl, CORNER)                                   # the corner, seen 35-39 cm ahead
    aim = ctl._remembered(np.array([[18.0, 1.0], [22.0, 1.0], [24.0, 1.5]]))
    assert aim is not None and aim[-1].tolist() == [39.0, 23.0]
    ctl2 = _ctl()                                        # without the memory
    _seen(ctl2, np.array([[18.0, 1.0], [22.0, 1.0], [24.0, 1.5]]))
    assert ctl2._remembered(np.array([[18.0, 1.0], [22.0, 1.0], [24.0, 1.5]])) is None


def test_memory_is_not_used_when_it_disagrees_or_is_old():
    ctl = _ctl()
    _seen(ctl, CORNER)
    assert ctl._remembered(STUB + [0.0, -8.0]) is None   # 8 cm off the remembered line
    ctl._mem_age = 0.6                                   # older than line_memory_s
    assert ctl._remembered(np.array([[18.0, 1.0], [22.0, 1.0], [24.0, 1.5]])) is None


def test_memory_is_not_used_for_a_long_line():
    ctl = _ctl()
    _seen(ctl, CORNER)
    long = np.column_stack([np.arange(15.0, 45.0, 4.0), np.zeros(8)])
    assert ctl._remembered(long) is None                 # seen far itself: becomes the memory
    assert ctl._mem_age == 0.0


# ---------------------------------------------------------- far line across the car
def _detect(ctl, dashes, tracking=True):
    """Run detect() on these dashes (no image: detection and the mat check bypassed)."""
    ctl.find_dashes = lambda frame: np.asarray(dashes, float)
    ctl._where_the_line_can_be = lambda d, frame: d
    ctl.dash_areas = np.full(len(dashes), 3.0)
    ctl.since_dashes = 0.0 if tracking else 5.0
    ctl.path = None
    ctl.detect(None)
    return ctl.path


def test_far_line_across_the_car_is_not_followed():
    assert PERCEPTION["across_start_cm"] == 28.0
    ctl = _ctl()
    across = [[31.0, -1.0], [32.0, 2.0], [33.0, 10.0], [34.0, 16.0]]   # race 21:22 at 9.8 s
    assert _detect(ctl, across) is None and ctl.rejected == "far_across"


def test_near_line_across_and_far_line_ahead_are_followed():
    ctl = _ctl()
    near_across = [[16.0, -2.0], [18.0, 4.0], [19.0, 9.0]]             # a sharp corner, near
    assert _detect(ctl, near_across) is not None
    ctl = _ctl()
    far_ahead = [[29.0, 0.0], [33.0, 1.0], [37.0, 2.0], [41.0, 3.0]]  # far but along the car
    assert _detect(ctl, far_ahead) is not None


def test_far_line_across_is_allowed_when_not_tracking():
    ctl = _ctl()                                         # car put down at an angle
    across = [[31.0, -1.0], [32.0, 2.0], [33.0, 10.0], [34.0, 16.0]]
    _detect(ctl, across, tracking=False)
    assert ctl.rejected != "far_across"


# ------------------------------------------------- border line cut up by mirrored lamps
def _mat_with(ctl, solids=(), dashes=()):
    """A picture of the pink mat with these lines on it, seen by the live camera (ground cm)."""
    import cv2
    img = np.full((360, 640, 3), (180, 105, 255), np.uint8)
    for line, width in [(s, 1.0) for s in solids] + [(d, 1.0) for d in dashes]:
        line = np.asarray(line, float)
        d = np.gradient(line, axis=0)
        n = np.column_stack([-d[:, 1], d[:, 0]]) / np.hypot(*d.T)[:, None] * width / 2
        poly = np.vstack([line + n, (line - n)[::-1]])
        cv2.fillPoly(img, [np.round(ctl._ground_to_image(poly)).astype(np.int32)], (20, 20, 20))
    return img


def _piece(a, b, n=6):
    return np.column_stack([np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)])


DASHES = [_piece((f, 0.0), (f + 3.2, 0.0)) for f in (14.0, 20.0, 26.0, 32.0)]
BORDER = _piece((12.0, 9.0), (26.0, 9.0), 12)
PIECES = [_piece((27.5, 9.0), (30.0, 9.0)), _piece((31.5, 9.0), (34.0, 9.0))]


def test_pieces_of_a_cut_border_line_are_not_dashes():
    ctl = _ctl()
    img = _mat_with(ctl, [BORDER], DASHES + PIECES)
    ctl.solid_piece = None
    assert (ctl.find_dashes(img)[:, 1] > 6).sum() == 2   # before: taken for dashes
    ctl.solid_piece = PERCEPTION["solid_piece_cm"]
    found = ctl.find_dashes(img)
    assert not (found[:, 1] > 6).any()
    assert (np.abs(found[:, 1]) < 2).sum() >= 3          # the real ones are all still there
    assert len(ctl.dash_areas) == len(found)


def test_next_dash_is_the_one_on_the_line_seen_a_moment_ago():
    """Race 2026-12-24 00:32 at 11.40 s: the line bends left, a border piece lies ahead."""
    dashes = np.array([[16.0, 0.0], [22.0, -1.0], [25.0, -6.0], [27.0, -11.0], [28.0, 2.0]])
    seen = np.array([[18.0, 0.0], [22.0, -1.0], [24.0, -3.5], [25.0, -6.0], [27.0, -11.0], [29.0, -17.0]])
    ends = {}
    for age in (0.05, 1.0):
        ctl = _ctl()
        ctl.since_dashes = 0.0
        ctl.dash_areas = np.array([3.2, 2.1, 0.4, 0.3, 0.7])
        ctl._mem, ctl._mem_age = ctl._to_odo(seen), age
        ends[age] = ctl.chain(dashes)[-1].tolist()
    assert ends[0.05] == [27.0, -11.0]                   # along the bend
    assert ends[1.0] == [28.0, 2.0]                      # too old: straight ahead, as before
