"""One SO-101 backend for every harness: calibrated twin, 5-DoF kinematics, RGB-only perception.

Core (harness-agnostic): ``So101Twin``, ``Pose5D`` / ``ArmKinematics``, ``CameraModel`` / ``localize``,
``TASKS``. Harness layers live in ``so101_adapter.integrations`` (aspire, capx, async_based) and
import their harness lazily, so the core installs anywhere.
"""

import os as _os
import sys as _sys

# Harnesses set MUJOCO_GL for their own simulators (CaP-X's launcher forces "egl"). Fix it up before MuJoCo
# is first imported: SO101_MUJOCO_GL wins (e.g. "osmesa" under WSL, which has no NVIDIA EGL); on macOS,
# where only "cgl"/"glfw" exist, "egl"/"osmesa" fall back to "cgl".
if _os.environ.get("SO101_MUJOCO_GL"):
    _os.environ["MUJOCO_GL"] = _os.environ["SO101_MUJOCO_GL"]
elif _sys.platform == "darwin" and _os.environ.get("MUJOCO_GL") in ("egl", "osmesa"):
    _os.environ["MUJOCO_GL"] = "cgl"

from .kinematics import ARM_JOINTS, ArmKinematics, IKResult, Pose5D, pose5d_from_any, pose5d_from_matrix  # noqa: E402
from .perception import CameraModel, Localization, localize, localize_by_color, segment_color, triangulate
from .tasks import TASKS, ObjectInfo, TaskSpec, custom_task
from .twin import ARMS, HOME_Q, So101Twin

__all__ = [
    "ARMS", "ARM_JOINTS", "HOME_Q", "TASKS", "ArmKinematics", "CameraModel", "IKResult", "Localization",
    "ObjectInfo", "Pose5D", "So101Twin", "TaskSpec", "custom_task", "localize", "localize_by_color", "pose5d_from_any",
    "pose5d_from_matrix", "segment_color", "triangulate",
]
