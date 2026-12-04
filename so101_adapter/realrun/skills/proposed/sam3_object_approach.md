# Proposed (by hand, 2026-12-03): the object-approach chain with SAM3

- status: proposed (not loaded into runs until the user promotes it, e.g. into grasp.md and localize.md)
- source: ASPIRE's own `cap-tool-usage` skill ("Object-approach tool chain: cap_localize_object -> cap_move_to_pose"),
  ported to this robot's tools.

## Find an object by what it is, not by colour

- **Do:** `localize_object(description, "overhead", height_m=<object's mid-height>)` with plain words ("the red cube",
  "the towel's near-left corner", "the blue cup"). Look at the returned image: candidate 1 is red, 2 blue, 3 yellow.
  Use the candidate whose mask is the object you mean; SAM3 returns guesses even for things that are not in view, and
  its scores are near 0 on this Mac build even for correct masks, so do not judge by the score.
- **Then:** hover above it with that arm and run `localize_object` again with the arm's wrist camera
  (`"<arm>_wrist"`): the wrist view is closer and its pose comes from the arm's joints.
- **Evidence:** 2026-12-03, offline on a real overhead frame of the rig (no run yet): the marker sheet came out at
  (0.00, -0.06) m, 0.20 x 0.18 m; the right gripper and the desk lamp were cut out cleanly. ~1.4 s per call.
- **Status:** unconfirmed.

## Grasp a solid object (a cube, a cup, a block)

- **Do:** `localize_object` for its centre -> `plan_grasp(arm, centre_xy, color=None, method="both",
description=<same words>)` (the arm scans it with the wrist camera, ~10-20 s) -> open the gripper a bit wider than
  the grasp's width -> `move_tool` 6 cm above the grasp's position at its pitch/yaw -> `move_tool` to the position ->
  close -> check the wrist image -> lift.
- **Evidence:** plan_grasp measured in the twin (12-03, 6 scenes, executed): DA3 + top-down lifted 5/6, DA3 +
  Contact-GraspNet 4/6. Not yet run on the real arms, and not yet with SAM3 masks.
- **Status:** unconfirmed.

## Cloth (a towel)

- **Do:** `localize_object("the towel's near-left corner", ...)` and the same for each corner you need, instead of
  guessing pixels; plan_grasp is for solid objects (a flat cloth gives its depth almost nothing to grip).
- **Evidence:** none yet.
- **Status:** unconfirmed.
