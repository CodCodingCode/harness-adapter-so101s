"""The one robot interface every SO-101 tool talks to, with the twin implementation.

A ``Robot`` is two 5-DoF arms with grippers and calibrated RGB cameras. Tools (segmentation, depth, grasping,
IK, the Toolkit) take a Robot and never ask which harness, simulator or station is behind it:

- ``TwinRobot``: the calibrated MuJoCo twin (twin.So101Twin).
- ``realrun.station_robot.StationRobot``: the real arms through the station.

Write a new backend by implementing these methods; every tool and every harness port then works on it.
Results are ``MoveResult``s: a refused or failed motion is reported (``ok=False`` with the reason), never raised,
so a harness can turn it into its own error type.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..kinematics import ArmKinematics, Pose5D
from ..perception import CameraModel
from ..skills import LOOK_Q, MoveResult, move_to

ARMS = ("left", "right")


@runtime_checkable
class Robot(Protocol):
    arms: tuple[str, ...]
    camera_names: tuple[str, ...]

    def camera(self, name: str) -> CameraModel:
        """Calibrated model of camera ``name`` at the arms' current joints (wrist cameras move with the arm)."""

    def frame(self, name: str) -> np.ndarray:
        """Current RGB image (H, W, 3) uint8 of camera ``name``."""

    def joints(self, arm: str) -> np.ndarray:
        """Current (or last commanded) joint angles, rad, (5,)."""

    def kinematics(self, arm: str) -> ArmKinematics:
        """5-DoF FK/IK of ``arm`` at this robot's tool point and joint ranges."""

    def tool_position(self, arm: str) -> np.ndarray:
        """Tool point (between the fingertips) in world metres."""

    def gripper_opening(self, arm: str) -> float:
        """0 closed .. 1 open, measured if the backend can, else commanded."""

    def move_tool(self, arm: str, pose: Pose5D) -> MoveResult:
        """Straight-line motion of the tool point to a 5-DoF pose, checked by the backend's own safety rules."""

    def move_joints(self, arm: str, q) -> MoveResult:
        """Joint-space motion to ``q`` (rad)."""

    def set_gripper(self, arm: str, opening: float) -> MoveResult:
        """0 closed .. 1 open."""

    def home(self, arm: str) -> MoveResult:
        """The backend's rest posture."""

    def clear_view(self) -> MoveResult:
        """Move the arms out of the overhead camera's view of the table (before locating objects)."""


class TwinRobot:
    """Robot over the calibrated twin (So101Twin). Ground truth is never exposed through this class."""

    def __init__(self, twin, *, home_q=None, move_steps: int = 3):
        from ..twin import HOME_Q

        self.twin = twin
        self.arms = ARMS
        self.camera_names = tuple(twin.camera_names)
        self.home_q = {a: np.asarray((home_q or {}).get(a, HOME_Q), float) for a in ARMS}
        self.move_steps = move_steps

    @property
    def model(self):
        """The MuJoCo model (for tools that build their own kinematic/collision model, e.g. PyrokiIK)."""
        return self.twin.model

    def camera(self, name: str) -> CameraModel:
        return self.twin.camera(name)

    def frame(self, name: str) -> np.ndarray:
        return self.twin.render(name)

    def self_mask(self, view) -> np.ndarray:
        """Pixels of an undistorted view (depth.View) that see the robot itself (optional Robot method; depth
        tools drop them)."""
        from ..depth import self_mask

        return self_mask(self.twin.model, self.twin.data, view)

    def jaw_collisions(self, arm: str, q, opening: float) -> list[str]:
        """What the gripper would touch at joints ``q`` with the jaws at ``opening`` (optional Robot method: grasp
        planners skip poses where the open jaws hit the robot or the table). Empty list = clear."""
        return self.twin.jaw_collisions(arm, q, opening)

    def robot_pixels(self, name: str, size: tuple[int, int] | None = None) -> np.ndarray:
        """(H, W) bool: pixels of camera ``name``'s delivered image that see the robot itself (optional Robot
        method; colour segmentation drops them, so a wrist camera's own jaws are never taken for an object).
        ``size`` = (W, H) of the image, default the camera's delivered size."""
        from ..depth import robot_pixels

        if size is None:
            h, w = self.frame(name).shape[:2]
            size = (w, h)
        return robot_pixels(self.twin.model, self.twin.data, self.camera(name), size)

    def joints(self, arm: str) -> np.ndarray:
        return self.twin.q(arm).copy()

    def kinematics(self, arm: str) -> ArmKinematics:
        return self.twin.kinematics[arm]

    def tool_position(self, arm: str) -> np.ndarray:
        return np.asarray(self.twin.arm_state(arm).tool_position, float)

    def gripper_opening(self, arm: str) -> float:
        return float(self.twin.gripper_opening(arm))

    def move_tool(self, arm: str, pose: Pose5D) -> MoveResult:
        return move_to(self.twin, arm, pose, steps=self.move_steps)

    def move_joints(self, arm: str, q) -> MoveResult:
        done, ticks = self.twin.move_joints(arm, np.asarray(q, float))
        return MoveResult(bool(done), ticks, "" if done else "joint target not reached (blocked or out of range)")

    def set_gripper(self, arm: str, opening: float) -> MoveResult:
        done, ticks = self.twin.set_gripper(arm, float(np.clip(opening, 0.0, 1.0)))
        return MoveResult(True, ticks, "" if done else "gripper stopped on something")

    def home(self, arm: str) -> MoveResult:
        return self.move_joints(arm, self.home_q[arm])

    def clear_view(self) -> MoveResult:
        total, ok = 0, True
        for arm in getattr(self.twin, "look_arms", ARMS):
            done, ticks = self.twin.move_joints(arm, LOOK_Q[arm], max_ticks=300, tolerance=0.05)
            ok, total = ok and done, total + ticks
        return MoveResult(ok, total, "" if ok else "look posture not reached")
