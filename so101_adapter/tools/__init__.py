"""Harness-agnostic SO-101 tools: one robot interface, swappable perception / depth / grasping / IK, and neutral
tool specs that any harness (ASPIRE, CaP-X, Async-based, your own agent loop) ports in its own style.

Nothing in this package imports a harness. Heavy models (SAM3 service, Depth Anything 3, Contact-GraspNet, PyRoki)
load lazily, only when that backend is chosen.

    robot     = TwinRobot(twin)            # or realrun.station_robot.StationRobot(executor)
    kit       = Toolkit.from_env(robot)    # SO101_SEGMENTER / SO101_DEPTH / SO101_GRASPER / SO101_IK
    specs     = kit.specs()                # ToolSpec: name, description, JSON schema, fn
    anthropic = [s.anthropic() for s in specs]
"""

from .depth import DA2Depth, DA3Depth, DepthCloud, DepthEstimator, depth_cloud, make_depth
from .grasp import ContactGraspNetGrasper, GraspPlanner, TopDownGrasper, make_grasper
from .ik import DlsIK, IKSolver, PyrokiIK, make_ik, pyroki_available, to_pose5d
from .robot import ARMS, Robot, TwinRobot
from .segment import AutoSegmenter, ColorSegmenter, Mask, Sam3Segmenter, Segmenter, make_segmenter
from .spec import ToolSpec, call, namespace, python_api_doc
from .toolkit import KnownObject, Toolkit, yaw_choices
from .verify import Verifier
from .preview import draw_ghost

__all__ = [
    "ARMS", "Robot", "TwinRobot",
    "Segmenter", "Mask", "ColorSegmenter", "Sam3Segmenter", "AutoSegmenter", "make_segmenter",
    "DepthEstimator", "DA3Depth", "DA2Depth", "DepthCloud", "depth_cloud", "make_depth",
    "GraspPlanner", "TopDownGrasper", "ContactGraspNetGrasper", "make_grasper",
    "IKSolver", "DlsIK", "PyrokiIK", "make_ik", "pyroki_available", "to_pose5d",
    "Toolkit", "KnownObject", "yaw_choices",
    "ToolSpec", "call", "namespace", "python_api_doc",
    "Verifier", "draw_ghost",
]
