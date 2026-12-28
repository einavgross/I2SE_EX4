"""Tuning constants for the real car's lane math, all in one place.

Every value here is passed to LaneFollower by run_car.py (LIVE_CONTROLLER). The simulator
does not use them: its defaults leave all of this off. Distances are in cm on the ground,
in the follower's frame: fwd (ahead of the rear axle) and right.
"""

# --------------------------------------------------------------------------------------
# Step 1 - lane topology and smooth curve fitting (perception sanity)
# --------------------------------------------------------------------------------------
PERCEPTION = dict(
    # Even out the light (uneven light, shadows, thin glare) in the ground view before the
    # mat and the lines are looked for: controller/light_filter.py. False = without.
    light_filter=True,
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
    # ...compared over the first shift_near_cm of the new line only: a jump to another
    # line moves all of it, while a corner just coming into view bends away further on
    # (comparing all of it rejected the real line at sharp corners, race 2026-12-21 23:13).
    shift_near_cm=12.0,
    # Sharp corners: dashes are linked with at most 40 deg of turn (link_max_turn_deg), but
    # at the ~90 deg corners the line turns ~45 deg per dash, so the chain stopped and
    # pointed straight on. When no dash continues the line, the next one may turn up to
    # link_sharp_deg, if it is within link_sharp_cm and a full-size dash (pieces of the
    # solid lines next to the track are ~1 cm^2; real dashes 2-3.4 cm^2).
    link_sharp_deg=60.0,
    link_sharp_cm=9.0,
    link_sharp_area_cm2=1.6,
    # Faint dashes: a dash is dark compared with the whole view (dark_ratio of the bright
    # mat). Far, blurred dashes on a bright part of the mat are not, and the line was lost
    # just before a sharp corner (race 2026-12-21 22:32). Also count blobs darker than
    # this share of the mat around them (local_bg_cm wide). Only added as extra dashes.
    local_dark_ratio=0.8,
    local_bg_cm=4.0,
    # While tracking, a line that starts across_start_cm or further away and runs more
    # than across_deg across the car is another part of the track, not this line (race
    # 2026-12-23 21:22: lost in a corner, it followed such a line off the mat). In five
    # good races only 0.24 % of the followed lines looked like that.
    across_start_cm=28.0,
    across_deg=60.0,
    # Ceiling lamps mirrored in the black border line cut it into dash-size pieces, and the
    # car followed them off the mat (race 2026-12-24 00:32, twice at the same corner; the
    # track lay the other way round than in the good races, facing the row of lamps).
    # Blobs that go on within solid_piece_cm where a solid line (solid_min_cm or longer)
    # ends are pieces of it, not dashes. Real dashes are half a lane (9 cm) beside it.
    solid_piece_cm=7.0,
    solid_min_cm=12.0,
    # Tracks drawn with long, widely spaced dashes (races 2026-12-27: dashes of 8-13 cm in
    # the corners, 10-12 cm apart; they were not seen as dashes, and the car drove straight
    # off). Dashes up to long_dash_cm count too, but only to go on where the line would
    # otherwise end, for a piece of a border line can be as long. There, a long dash, or two
    # dashes longer than long_link_from_cm, may be long_link_cm apart and turn up to
    # long_link_deg. Tracks with short dashes are driven as before.
    long_dash_cm=13.0,
    long_link_cm=14.0,
    long_link_deg=75.0,
    long_link_from_cm=5.5,
    # At a sharp corner a piece of the border line lies straight ahead, across the end of the
    # straight. It was linked, 10 cm away, over the next dash of the bend, 6 cm away (race
    # 2026-12-27 18:20). A dash within near_turn_cm that turns up to near_turn_deg comes
    # first when it is closer than near_turn_ratio of the way to the one straight ahead.
    near_turn_cm=7.0,
    near_turn_deg=75.0,
    near_turn_ratio=0.75,
    # The next dash: one within follow_seen_cm of the middle line seen in the last
    # follow_seen_s comes before one that only lies straighter ahead.
    follow_seen_s=0.25,
    follow_seen_cm=3.0,
)


# --------------------------------------------------------------------------------------
# Step 2 - curvature-aware control and slew-rate limits (control stability)
# --------------------------------------------------------------------------------------
CONTROL = dict(
    # Pure pursuit: target curvature kappa = 2 sin(alpha) / L to the look-ahead point on
    # the fitted line, low-passed with this time constant (EMA). Longer = smoother but
    # later: 0.05 s already made the simulator swing at 30 %.
    kappa_tau_s=0.03,
    # L is kept between these (cm). A look-ahead point close to the car (a short chain)
    # would give a huge kappa and a wheel swing for a small sideways error; a far one (the
    # chain starts beyond the 22 cm look-ahead, e.g. after a yawed start) would steer too
    # little, and with 0.25 s latency the simulator left the mat.
    pursuit_min_l_cm=22.0,
    pursuit_max_l_cm=30.0,
    # A line that ends before the look-ahead (2-3 dashes in a sharp corner) is continued
    # straight along its last ~5 cm up to it. Aiming at its last dash, which is almost
    # straight ahead while the line runs off to the side, straightened the wheel mid-turn
    # (race 2026-12-23 19:48, a second track with sharper corners: 77 -> 52 %, off the mat).
    extend_short_line=True,
    # Line memory: a line seen reaching line_memory_reach_cm past the look-ahead is kept
    # (moved with the car's dead-reckoned motion) for line_memory_s. While only a short
    # piece is seen that ends within line_memory_tol_cm of it, the piece is continued
    # with it. A sharp corner is seen ~35 cm ahead and then leaves the narrow view
    # (races 2026-12-23 19:48, 20:01: the short piece alone steered straight on).
    line_memory_s=0.5,
    line_memory_reach_cm=8.0,
    line_memory_tol_cm=4.0,
    # One frame may change kappa at most this much (1/cm): only outliers are cut. A sharp
    # corner moves kappa ~0.02-0.03 per frame and must pass (the old 8 deg/frame clamp on
    # the angle cost 2-3 frames at the corner of race 2026-12-21 21:49).
    kappa_jump_per_cm=0.04,
    limits_kappa_jump_per_cm=0.005,  # following the solid lines only: trusted less
    # Steering slew-rate clamp: |u_t - u_t-1| <= delta_u_max (Wheel % per frame).
    delta_u_max=15.0,
    # Speed from curvature: v = clip(v_max / (1 + k_kappa |kappa|), v_min, v_max), with
    # v_min = 80 % of the limit (slower turns were too slow on the real car). 10 reaches
    # v_min at a 30 deg target, like the old rule; 2-4 took the corners too fast (the
    # simulator left the track at 30 %).
    k_kappa=10.0,
    # Straights: the car zigzagged (race 2026-12-24 22:36: wheel +-20 %, every ~1.2 s). It
    # reacts straight_delay_s late (0.16 s + 0.05 s for the servo), and on a straight, where
    # it drives faster, it turns 4.2 deg/s per 1 % of wheel (2.4 in corners), so every error
    # was corrected twice. There it aims from where the commands already sent will have
    # taken it. All measured in that race: the wheel that really drives straight is 42.5 %.
    straight_delay_s=0.21,
    straight_yaw_gain=4.2,
    straight_wheel=42.5,
    straight_cms=30.0,
    # What counts as a straight: the line is seen straight_reach_cm or further and bends less
    # than this over all of it (fully on / off, deg), and the wheel stayed within this of
    # straight for the last 6 frames (fully on / off, %). Otherwise nothing changes: in the
    # corners the car steers exactly as in that race.
    straight_reach_cm=30.0,
    straight_bend_deg=(10.0, 22.0),
    straight_wheel_max=(22.0, 28.0),
)


# --------------------------------------------------------------------------------------
# Step 3 - covariance-gated state hold and safe LOST recovery
# --------------------------------------------------------------------------------------
STATE = dict(
    # A Kalman filter keeps where the line is: e_y (cm, sideways) and e_psi (deg, its
    # heading), both 12 cm ahead of the rear axle (where the camera sees it well), predicted from the steering and speed sent and the line's
    # last curvature. While the line is lost the car keeps driving along this held line.
    # Process noise per second while the line is seen / lost (cm^2/s, deg^2/s): the
    # larger the lost value, the sooner the car gives up.
    kf_q=(5.0, 100.0),
    kf_q_lost=(20.0, 150.0),
    # Measurement noise of the fitted line (cm^2, deg^2), times kf_r_low_conf for a
    # line of only 2 dashes and kf_r_limits for the lane middle found from the solid lines.
    # A measurement more than kf_gate (squared sigmas) from the estimate is ignored, up to
    # 2 frames in a row (a misread); the 3rd restarts the filter from the measurement.
    kf_r=(2.0, 25.0),
    kf_gate=16.0,
    kf_r_low_conf=3.0,
    kf_r_limits=4.0,
    # Stop (LOST - STOPPED, Speed 0) when trace(P) > p_max for p_max_frames frames in a
    # row (high_uncertainty): about 1 s after the line was lost.
    p_max=150.0,
    p_max_frames=3,
    # ...or at once when less than tau_track of the view within track_near_cm of the car
    # is the pink mat (off_track). On the mat: 64 % or more; off it: 0 %.
    tau_track=0.3,
    track_near_cm=25.0,
    # When the line is found again, the wheel moves from the held value to the new one
    # over this time (s), on top of the slew-rate limits.
    blend_s=0.2,
    log_events=True,                 # print every LOST reason change on the console
)


# --------------------------------------------------------------------------------------
# Safe recovery after LOST (race 2026-12-22 00:24: lost in a sharp curve, the car swung
# the wrong way, then came back to full speed on the first frame it saw a line again)
# --------------------------------------------------------------------------------------
RECOVERY = dict(
    # After the line was lost, Speed stays at v_min (the curve speed) until the line has
    # been seen on this many frames in a row: one noisy sighting is not enough.
    reacq_frames=4,
    # While lost, hold the wheel the car had just before (smoothed over hold_smooth_s, so a
    # last misread frame does not set it), and let it return to straight only slowly
    # (time constant hold_decay_s), instead of steering along a guessed line.
    hold_decay_s=1.5,
    hold_smooth_s=0.15,
    # A line seen more than this many degrees across the car does not update the Kalman
    # filter (extended to 12 cm ahead it lands far off); a held line that leaves the view
    # is not drawn.
    kf_max_heading_deg=60.0,
    # A line whose target is nearer than the view's edge, or flips to the other side by
    # more than this many degrees in one frame, is rejected (at most 2 frames in a row).
    flip_max_deg=45.0,
    # Sharp corners at the mat edge (races 2026-12-22 00:51 and 01:03): the line leaves the
    # view while the turn still tightens, so the smoothed wheel is too little. Hold the
    # hardest turn of the last 0.3 s instead (same side), unchanged for hold_keep_s, then
    # the slow return above.
    hold_peak_turn=True,
    hold_keep_s=0.4,
    # While turning hard (smoothed wheel more than turn_wide_min from 50), look for the
    # line further out on that side: dashes up to turn_wide_dash_cm, chain starts up to
    # turn_wide_start_cm (instead of 25 / 18 cm). The other side stays narrow.
    turn_wide_dash_cm=40.0,
    turn_wide_start_cm=30.0,
    turn_wide_min=20.0,
    # Lost in such a turn: finish it blind. Instead of stopping when p_max is reached (~0.8 s),
    # go on at the held wheel until the car has turned blind_turn_deg since the line was
    # lost, measured from the room in the picture, or blind_turn_max_s at most. Off the mat it
    # still stops at once. In eight good races 95 % of the lines lost in a turn were found
    # again within 113 deg; with a weak battery the car got only ~40 deg in 0.8 s.
    blind_turn_deg=120.0,
    blind_turn_max_s=4.0,
    # Turning slower than this on average (deg/s): the car is stuck, or the walls show nothing
    # to measure the turn by. Then it stops as before. The slowest real U-turn was 47 deg/s.
    blind_turn_min_rate=15.0,
)
