"""The real arms as a toolkit Robot (so101_adapter.tools.robot.Robot), over the station executor.

``StationRobot(executor)`` wraps a ``live_agent.RealExecutor`` from the outside (that module is not changed): every
motion still goes through the executor's own safety checks (5-DoF IK in the real ranges and the wrist-roll planning
band, tool z floor, joint speed cap, arm-to-arm clearance with slow-down and stop-at-touch, table clearance, the
wrist camera kept outward) and then the station's own IK, speed cap, deadman and Esc/Stop. A refusal comes back as
``MoveResult(ok=False, reason="REFUSED ...")``; nothing moves.

With it, any toolkit-based harness port runs on the real rig unchanged:

    kit = Toolkit(StationRobot(executor))
    kit.locate("red cube"); kit.move_tool("right", ...)

Camera models are the twin's calibrated ones posed at the COMMANDED joints (the station streams frames, not
joint-accurate poses), so wrist-camera geometry is good to a few mm once the arm has settled.
"""

from __future__ import annotations

import numpy as np

from ..kinematics import ArmKinematics, Pose5D
from ..perception import CameraModel
from ..skills import MoveResult
from .live_agent import SIDES


def _result(msg: str) -> MoveResult:
    ok = not str(msg).startswith("REFUSED")
    return MoveResult(ok, 0, "" if ok else str(msg))


class StationRobot:
    def __init__(self, executor):
        self.ex = executor
        self.arms = tuple(SIDES)
        self.camera_names = ("overhead", "left_wrist", "right_wrist")

    @property
    def model(self):
        return self.ex.twin.model

    def camera(self, name: str) -> CameraModel:
        return self.ex._camera(name)

    def frame(self, name: str) -> np.ndarray:
        frames = self.ex.frames()
        if name not in frames:
            raise ValueError(f"no frame from camera {name!r} (have {sorted(frames)})")
        return frames[name]

    def joints(self, arm: str) -> np.ndarray:
        return np.asarray(self.ex.q[arm], float).copy()

    def kinematics(self, arm: str) -> ArmKinematics:
        return self.ex.twin.kinematics[arm]

    def tool_position(self, arm: str) -> np.ndarray:
        measured = self.ex.state().get(arm, {}).get("measured_tool_xyz_m")
        if measured is not None:
            return np.asarray(measured, float)
        return np.asarray(self.kinematics(arm).fk(self.joints(arm))[0], float)

    def gripper_opening(self, arm: str) -> float:
        st = self.ex.state().get(arm, {})
        return float(st.get("measured_gripper", st.get("commanded_gripper", self.ex.g[arm])))

    def move_tool(self, arm: str, pose: Pose5D) -> MoveResult:
        x, y, z = pose.position
        return _result(self.ex.move_tool(arm, x, y, z, pose.pitch_deg, pose.yaw_deg))

    def move_joints(self, arm: str, q) -> MoveResult:
        q = np.asarray(q, float)
        lo, hi = self.kinematics(arm).limits.T
        if np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
            return MoveResult(False, 0, f"REFUSED move_joints {arm}: outside the planning joint ranges. Nothing moved.")
        return _result(self.ex._commit(arm, self.ex._joint_rows(arm, [q]), f"move_joints {arm}"))

    def set_gripper(self, arm: str, opening: float) -> MoveResult:
        return _result(self.ex.gripper(arm, float(opening)))

    def home(self, arm: str) -> MoveResult:
        return _result(self.ex.home(arm))

    def clear_view(self) -> MoveResult:
        # The rig's start pose (set by hand on 2026-12-01) already keeps both arms clear of the overhead view, and
        # the twin's LOOK posture is not checked on the real arms, so this does not move anything.
        return MoveResult(True, 0, "real rig: no motion; the start pose keeps the overhead view clear")
