"""Harness-agnostic SO-101 skills on top of the twin: look, localize, grasp, place.

These are the building blocks every harness layer re-exposes in its own API style. They use only what
the real rig has: joint state, gripper, RGB cameras. Ground truth is never read here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import Pose5D
from .perception import Localization, localize, segment_color

# Arm postures that clear the overhead camera's view of the table: each arm pans OUTWARD (left -, right +)
# and folds without self-contact. Measured on the twin, 8/8 layouts: cube localized < 3 mm, no contacts.
# (At home the arms hide the cube from the overhead camera in ~half the layouts; panning INWARD jams the
# left jaw on the right arm's camera box.)
LOOK_Q = {"left": np.array([-1.6, -1.0, 0.9, 1.2, 0.0]), "right": np.array([1.6, -1.0, 0.9, 1.2, 0.0])}


@dataclass(frozen=True)
class MoveResult:
    ok: bool
    ticks: int
    reason: str = ""
    position_error_m: float = 0.0


def look(twin, arms=None, max_ticks: int = 300) -> MoveResult:
    """Move arms (default: twin.look_arms) to their camera-clearing posture."""
    total, ok = 0, True
    for arm in arms or twin.look_arms:
        done, ticks = twin.move_joints(arm, LOOK_Q[arm], max_ticks=max_ticks, tolerance=0.05)
        ok, total = ok and done, total + ticks
    return MoveResult(ok, total, "" if ok else "look posture not reached")


def localize_object(twin, name: str, cameras=None) -> Localization:
    """RGB-only localization of a task object by its colour (see perception.localize)."""
    info = twin.task.object(name)
    views = []
    for cam in cameras or twin.camera_names:
        masks = segment_color(twin.render(cam), info.color)
        if info.kind == "target":
            # Flat targets: keep the largest blob; cubes: also the largest (one per colour in these tasks).
            pass
        if masks:
            views.append((twin.camera(cam), masks[0]))
    return localize(views, height_m=info.height_m, expected_size_m=info.size_m, square=info.kind == "cube")


def move_to(twin, arm: str, pose: Pose5D, *, max_ticks: int = 400, tolerance_m: float = 0.006,
            steps: int = 1, corrections: int = 2) -> MoveResult:
    """IK to a 5-DoF pose and servo there; ``steps`` > 1 interpolates the tool position in a straight line.
    ``corrections`` re-aims by the measured tool error to cancel servo droop.

    The target itself must be reachable (else the refusal carries its reason). The straight line is preferred,
    not required: when a point along it is out of reach at this pitch (a line from the look posture to a cube
    near the shoulder passes inside the arm's inner reach, 2026-12-03), the arm goes there in joint space."""
    start = twin.arm_state(arm).tool_position
    q = twin.q(arm)
    # A given yaw is honoured exactly when it can be: yaw + 180 is the same grasp only for symmetric jaws (on the
    # mirrored Fin-Ray build it puts the moving jaw on the other side: into the shoulder, 2026-12-03).
    exact = pose.yaw_deg is not None
    final = twin.solve_ik(arm, pose, q_init=q, symmetric_jaw=False) if exact else None
    if final is None or not final.ok:
        exact = False
        final = twin.solve_ik(arm, pose, q_init=q)
    if not final.ok:
        return MoveResult(False, 0, final.reason, final.position_error_m)
    path = []
    for k in range(1, steps):
        point = start + (np.asarray(pose.position) - start) * k / steps
        ik = twin.solve_ik(arm, Pose5D(tuple(point), pose.pitch_deg, pose.yaw_deg), q_init=q, symmetric_jaw=not exact)
        if not ik.ok:
            path = []                                   # no straight line at this pitch: joint space instead
            break
        q = ik.q
        path.append(q)
    end = twin.solve_ik(arm, pose, q_init=q, symmetric_jaw=not exact) if path else final
    path.append(end.q if end.ok else final.q)
    ticks = 0
    for k, q in enumerate(path, start=1):
        done, used = twin.move_joints(arm, q, max_ticks=max_ticks if k == len(path) else max_ticks // 2,
                                      tolerance=0.01 if k == len(path) else 0.05)
        ticks += used
    # The position servos sag under gravity (as the real ones do): measure, re-aim by the error, repeat.
    goal = np.asarray(pose.position, float)
    aim = goal.copy()
    for _ in range(corrections):
        err_vec = goal - twin.arm_state(arm).tool_position
        if np.linalg.norm(err_vec) <= tolerance_m * 0.5:
            break
        aim = aim + err_vec
        ik = twin.solve_ik(arm, Pose5D(tuple(aim), pose.pitch_deg, pose.yaw_deg), q_init=twin.q(arm),
                           symmetric_jaw=not exact)
        if not ik.ok:
            break
        _, used = twin.move_joints(arm, ik.q, max_ticks=max_ticks // 2, tolerance=0.005)
        ticks += used
    err = float(np.linalg.norm(twin.arm_state(arm).tool_position - goal))
    return MoveResult(err <= tolerance_m, ticks, "" if err <= tolerance_m else f"arrived {err * 1000:.1f} mm off", err)


def grasp_pose(loc: Localization, *, z_offset_m: float = 0.0, pitch_deg: float = 90.0) -> Pose5D:
    """Top-down grasp at a localized cube: jaws close across its faces (yaw = cube yaw)."""
    center = np.asarray(loc.position, float)
    return Pose5D((center[0], center[1], center[2] + z_offset_m), pitch_deg, loc.yaw_deg or 0.0)


def pick_and_place(twin, obj: str, target: str, arm: str = "left") -> tuple[bool, list[str]]:
    """Reference program (the 'oracle' each harness layer reproduces in its own API)."""
    log = []
    look(twin)
    cube = localize_object(twin, obj)
    goal = localize_object(twin, target)
    log.append(f"{obj}: {None if cube.position is None else cube.position.round(3)} yaw {cube.yaw_deg}; "
               f"{target}: {None if goal.position is None else goal.position.round(3)}")
    if not (cube.ok and goal.ok):
        return False, log + [cube.reason or goal.reason]
    twin.set_gripper(arm, 1.0)
    for pose, label, steps in ((grasp_pose(cube, z_offset_m=0.06), "above", 1),
                               (grasp_pose(cube, z_offset_m=-0.004), "descend", 3)):
        r = move_to(twin, arm, pose, steps=steps)
        log.append(f"{label}: {r}")
        if not r.ok:
            return False, log
    twin.set_gripper(arm, 0.0)
    held = twin.held_object(arm)
    log.append(f"closed; holding {held}")
    lift = grasp_pose(cube, z_offset_m=0.08)
    log.append(f"lift: {move_to(twin, arm, lift, steps=3)}")
    gx, gy = goal.position[:2]
    over = Pose5D((gx, gy, cube.position[2] + 0.08), 90.0, cube.yaw_deg or 0.0)
    log.append(f"over goal: {move_to(twin, arm, over)}")
    down = Pose5D((gx, gy, cube.position[2] + 0.01), 90.0, cube.yaw_deg or 0.0)
    log.append(f"lower: {move_to(twin, arm, down, steps=3)}")
    twin.set_gripper(arm, 1.0)
    log.append(f"retreat: {move_to(twin, arm, over, steps=2)}")
    twin.step(int(0.5 * twin.control_hz))
    return twin.task_success(), log
