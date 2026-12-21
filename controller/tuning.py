"""Tuning constants for the real car's lane math, all in one place.

Every value here is passed to LaneFollower by run_car.py (LIVE_CONTROLLER). The simulator
does not use them: its defaults leave all of this off. Distances are in cm on the ground,
in the follower's frame: fwd (ahead of the rear axle) and right.
"""

# --------------------------------------------------------------------------------------
# Step 1 - lane topology and smooth curve fitting (perception sanity)
# --------------------------------------------------------------------------------------
PERCEPTION = dict(
    # Topology: on every scanline across the lane, left limit < dashed line < right limit.
    # A limit with more than this share of its points on the wrong side of the dashed line
    # (it crosses or folds over it) is dropped.
    topology_max_wrong=0.2,
    # Folded / self-intersecting lines: total variation of the heading along a line, in
    # degrees per cm of line. Above this, the line zigzags or folds and is rejected.
    fold_max_deg_per_cm=8.0,
    # Robust fit of the dashed line: a degree-2 curve x(s), y(s) in the distance s along
    # it, fitted with the Huber loss (dashes further than this from the curve count less).
    fit_huber_cm=1.0,
    fit_for_control=True,           # steer by the fitted curve (False: by the raw dashes)
    # Physical curvature bound: the track's sharpest turn has a radius of ~15 cm and the
    # car turns no tighter than ~10 cm. A fitted line curving more sharply is not the lane.
    kappa_max_per_cm=1 / 8.0,
    # A new line further than this from the last accepted line (where they overlap; the
    # old line moved with the car's estimated motion) is a jump to another line. Good lines
    # move 95 % within 4-5 cm, 99 % within 8-11 cm. Only checked while the last accepted
    # line is younger than max_age (an old reference would reject the real line).
    max_shift_cm=8.0,
    shift_max_age_s=0.15,
)
