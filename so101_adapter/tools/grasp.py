"""Grasp planners: object point cloud -> 5-DoF SO-101 grasps, checked against an arm's IK. Harness-neutral.

- ``TopDownGrasper``: no model. Straight-down grasps across the sides of the cloud's footprint rectangle (four jaw
  yaws), kept when the arm reaches both the grasp and a pre-grasp above it. Where straight down is just out of
  reach (far from the arm, the pre-grasp hover is the first to go), it tilts the fingers 10 then 20 deg (pitch 80,
  70) and scores that a little lower. Works on a carved cloud (no depth).
- ``ContactGraspNetGrasper``: Contact-GraspNet's 6-DoF grasps on a metric cloud (e.g. Depth Anything 3), turned into
  5-DoF targets (``grasps.to_so101``): approach in the arm's vertical plane or near vertical, jaws wide enough, IK ok.

Both return ``grasps.Grasp`` (position = tool point between the fingertips, pitch, jaw yaw, width, score, arm).
``make_grasper("top-down" | "contact-graspnet")``; env ``SO101_GRASPER``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from ..grasps import Grasp, GraspNet, to_so101
from ..kinematics import Pose5D

MAX_OPENING_M = 0.09
PREGRASP_M = 0.06
TOP_DOWN_PITCHES = (90.0, 80.0, 70.0)   # straight down first; tilted only when it is out of reach
CLOSING_SWEEP = (1.0, 0.75, 0.5)        # openings checked at the grasp pose (below ~0.5 the jaws are on the object)


@runtime_checkable
class GraspPlanner(Protocol):
    name: str
    needs_depth: bool

    def plan(self, robot, target_points: np.ndarray, *, scene_points: np.ndarray | None = None,
             arms: Sequence[str] = ("left", "right"), view_pose: np.ndarray | None = None,
             max_candidates: int = 8) -> list[Grasp]:
        """Grasps, best first. A grasp no listed arm can do has ``arm=None`` and ``why_not`` set."""


class TopDownGrasper:
    name = "top-down"
    needs_depth = False

    def __init__(self, max_opening_m: float = MAX_OPENING_M, pregrasp_m: float = PREGRASP_M):
        self.max_opening_m, self.pregrasp_m = max_opening_m, pregrasp_m

    def plan(self, robot, target_points, *, scene_points=None, arms=("left", "right"), view_pose=None,
             max_candidates=8) -> list[Grasp]:
        import cv2

        pts = np.asarray(target_points, float).reshape(-1, 3)
        if len(pts) < 4:
            return []
        (cx, cy), (w, l), angle = cv2.minAreaRect((pts[:, :2] * 1000).astype(np.float32))
        top, bottom = float(pts[:, 2].max()), float(pts[:, 2].min())
        z = max(bottom + 0.6 * (top - bottom) - 0.004, 0.008)
        out: list[Grasp] = []
        for k in range(4):
            yaw = ((angle + 90.0 * k + 180.0) % 360.0) - 180.0
            width = (w if k % 2 == 0 else l) / 1000.0
            g = Grasp([cx / 1000.0, cy / 1000.0, z], 90.0, yaw, width, 0.0)
            if width > self.max_opening_m:
                g.why_not = f"needs {width * 1000:.0f} mm of opening"
                out.append(g)
                continue
            reasons = []
            # Optional Robot method: what the OPEN jaws would hit (the robot's own links, the other arm, the
            # table). Only the 4 yaws differ in which side the moving jaw is on, so a hit picks another of them.
            jaw_hits = getattr(robot, "jaw_collisions", None)
            for arm in arms:
                kin, q_now = robot.kinematics(arm), robot.joints(arm)
                hit_reason = ""
                for pitch in TOP_DOWN_PITCHES:
                    at = kin.solve(Pose5D(tuple(g.position), pitch, yaw), q_now, symmetric_jaw=False, random_restarts=2)
                    above = kin.solve(Pose5D((g.position[0], g.position[1], z + self.pregrasp_m), pitch, yaw), at.q,
                                      symmetric_jaw=False, random_restarts=2)
                    if at.ok and above.ok and callable(jaw_hits):
                        # open above it, and every opening the jaw sweeps through while closing at the grasp
                        # (a mirrored Fin-Ray blade tip swings down as it closes)
                        hits = set(jaw_hits(arm, above.q, 1.0))
                        for opening in CLOSING_SWEEP:
                            hits |= set(jaw_hits(arm, at.q, opening))
                        hits = sorted(hits)
                        if hits:
                            hit_reason = f"{arm}: the open jaws would hit {', '.join(hits)} (pitch {pitch:.0f})"
                            continue
                    if at.ok and above.ok:
                        travel = abs(float(at.q[4] - q_now[4]))
                        g.arm, g.pitch_deg = arm, pitch
                        g.score = float(1.0 - width / self.max_opening_m - 0.05 * travel - 0.01 * (90.0 - pitch) / 10.0)
                        break
                if g.arm:
                    break
                reasons.append(hit_reason or
                               f"{arm}: {(at if not at.ok else above).reason} (pitch {TOP_DOWN_PITCHES[-1]:.0f}-90)")
            g.why_not = "" if g.arm else "; ".join(reasons)
            out.append(g)
        out.sort(key=lambda g: (g.arm is None, -g.score))
        return out[:max_candidates]


class ContactGraspNetGrasper:
    name = "contact-graspnet"
    needs_depth = True

    def __init__(self, root: str | None = None, *, voxel_m: float = 0.003, passes: int = 3):
        self.root, self.voxel_m, self.passes = root, voxel_m, passes
        self._net = None

    @property
    def net(self) -> GraspNet:
        if self._net is None:
            self._net = GraspNet(self.root)
        return self._net

    def plan(self, robot, target_points, *, scene_points=None, arms=("left", "right"), view_pose=None,
             max_candidates=8) -> list[Grasp]:
        target = np.asarray(target_points, float).reshape(-1, 3)
        if len(target) < 20:
            return []
        if view_pose is None:
            raise ValueError("Contact-GraspNet needs view_pose: the OpenCV camera pose the cloud is expressed in")
        scene = target if scene_points is None else np.concatenate([np.asarray(scene_points, float), target])
        G, S, _, W = self.net.predict(scene, target, view_pose, voxel_m=self.voxel_m, passes=self.passes)
        return to_so101(G, S, W, {a: robot.kinematics(a) for a in arms}, arms=tuple(arms))[:max_candidates]


def make_grasper(kind: str | None = None, **kw) -> GraspPlanner:
    kind = (kind or os.environ.get("SO101_GRASPER") or "top-down").lower()
    if kind in ("top-down", "topdown"):
        return TopDownGrasper(**kw)
    if kind in ("contact-graspnet", "graspnet", "cgn"):
        return ContactGraspNetGrasper(**kw)
    raise ValueError(f"unknown grasp planner {kind!r}: top-down | contact-graspnet")
