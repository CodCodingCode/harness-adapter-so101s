"""IK solvers for 5-DoF targets. Harness-neutral.

- ``DlsIK``: damped least squares on the 5-row task (position, pitch, jaw yaw) at the robot's own tool point and
  joint ranges (kinematics.ArmKinematics). No extra dependencies.
- ``PyrokiIK``: the same 5-DoF targets with collision costs (table, overhead-camera mount, the other arm, and the
  straight joint path from the current joints). Needs pyroki/JAX; built from the robot's MuJoCo model.

A 6-DoF request is turned into a Pose5D first (``to_pose5d``): one whose approach leaves the arm's vertical plane is
refused with the reason, because the arm has no joint for it.
``make_ik("dls" | "pyroki", robot)``; env ``SO101_IK``.
"""

from __future__ import annotations

import os
import threading
from typing import Protocol, runtime_checkable

import numpy as np

from ..kinematics import IKResult, Pose5D, pose5d_from_any


@runtime_checkable
class IKSolver(Protocol):
    name: str

    def solve(self, robot, arm: str, target: Pose5D, *, q_init=None, exact_yaw: bool = False) -> IKResult:
        """Joints for ``target``. ``exact_yaw``: the jaw yaw as given, not yaw + 180 (callers that check the final
        orientation exactly); otherwise either jaw direction is accepted."""


def to_pose5d(robot, arm: str, position, rotation) -> tuple[Pose5D | None, str]:
    """A 6-DoF pose (3x3 rotation, columns approach / y / jaw) -> Pose5D, or (None, why the arm cannot do it)."""
    return pose5d_from_any(np.asarray(position, float), np.asarray(rotation, float),
                           robot.kinematics(arm).pan_axis_xy())


class DlsIK:
    name = "dls"

    def solve(self, robot, arm, target, *, q_init=None, exact_yaw=False) -> IKResult:
        q0 = robot.joints(arm) if q_init is None else np.asarray(q_init, float)
        return robot.kinematics(arm).solve(target, q_init=q0, symmetric_jaw=not exact_yaw)


class PyrokiIK:
    name = "pyroki"

    def __init__(self, model, *, require_clear_path: bool = True, warmup: bool = True):
        from ..pyroki_ik import So101PyrokiPair

        self.pair = So101PyrokiPair(model)
        self.require_clear_path = require_clear_path
        self.extra_obstacles: tuple = ()          # PyRoki CollGeoms (e.g. a heightmap from depth)
        # JAX compiles the collision check and the solver on their first call (seconds, on the first move). Do it
        # now, on a background thread, while the run is still starting; solve() waits for it if it is not done.
        self.warmup_error: str | None = None
        self._warm: threading.Thread | None = None
        if warmup:
            self._warm = threading.Thread(target=self._warmup, daemon=True, name="pyroki-warmup")
            self._warm.start()

    def _warmup(self) -> None:
        try:
            self.pair.warmup()
        except Exception as e:                    # never fatal: the first solve compiles instead, as before
            self.warmup_error = f"{type(e).__name__}: {e}"

    def wait_warm(self, timeout: float | None = None) -> None:
        if self._warm is not None:
            self._warm.join(timeout)
            if not self._warm.is_alive():
                self._warm = None

    def solve(self, robot, arm, target, *, q_init=None, exact_yaw=False) -> IKResult:
        self.wait_warm()
        joints = {a: robot.joints(a) for a in robot.arms}
        if q_init is not None:
            joints[arm] = np.asarray(q_init, float)
        return self.pair.solve(arm, target, joints, extra=self.extra_obstacles, symmetric_jaw=not exact_yaw,
                               require_clear_path=self.require_clear_path)


def pyroki_available() -> bool:
    try:
        import pyroki  # noqa: F401
    except ImportError:
        return False
    return True


def make_ik(kind: str | None = None, robot=None) -> IKSolver:
    kind = (kind or os.environ.get("SO101_IK") or "dls").lower()
    if kind in ("dls", "so101"):
        return DlsIK()
    if kind == "pyroki":
        model = getattr(robot, "model", None)
        if model is None:
            raise ValueError("PyrokiIK needs a robot with a MuJoCo `model` (TwinRobot / StationRobot have one)")
        return PyrokiIK(model)
    raise ValueError(f"unknown IK solver {kind!r}: dls | pyroki")
