"""The SO-101 Toolkit: every capability as a plain function, for any harness to port.

    from so101_adapter.tools import Toolkit, TwinRobot
    kit = Toolkit(TwinRobot(twin))                       # or Toolkit(station_robot), or Toolkit.from_env(robot)
    kit.locate("red cube")                               # -> {"position": [...], "yaw_deg": ..., "size_m": [...]}
    kit.plan_grasps("red cube")                          # -> [{"position", "pitch_deg", "yaw_deg", "arm", ...}]
    kit.move_tool("left", 0.0, 0.15, 0.05, pitch_deg=90, yaw_deg=30)
    kit.specs()                                          # -> [ToolSpec]: name, description, JSON schema, fn

Pieces are swappable without touching any harness: ``segmenter`` (color / sam3 / auto), ``depth`` (none / da3 /
da2), ``grasper`` (top-down / contact-graspnet), ``ik`` (dls / pyroki). ``Toolkit.from_env`` reads SO101_SEGMENTER,
SO101_DEPTH, SO101_GRASPER, SO101_IK.

Return values are JSON-friendly (lists, floats, dicts) so they pass unchanged through LLM tool calls, RPC pipes and
logs. Errors a model should see and react to (unreachable, not visible, refused) come back as ValueError with the
reason; a harness maps that to its own error type.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..kinematics import Pose5D
from ..perception import localize
from .depth import DepthEstimator, make_depth, wrist_scan_cloud
from .grasp import GraspPlanner, make_grasper
from .ik import IKSolver, make_ik
from .robot import Robot
from .segment import ColorSegmenter, Segmenter, make_segmenter, without_robot
from .spec import ToolSpec, describe, obj

DEFAULT_HEIGHT_M = 0.03


@dataclass
class KnownObject:
    """What carving needs to place an object from masks alone: its height (and footprint edge, if known)."""
    name: str
    height_m: float
    size_m: float | None = None
    color: str | None = None
    square: bool = False


def _r(v, n=4):
    return [round(float(x), n) for x in np.asarray(v, float).ravel()]


@dataclass
class Toolkit:
    robot: Robot
    segmenter: Segmenter = field(default_factory=ColorSegmenter)
    depth: DepthEstimator | None = None
    grasper: GraspPlanner | None = None
    ik: IKSolver | None = None
    objects: list[KnownObject] = field(default_factory=list)
    overhead: str = "overhead"

    def __post_init__(self):
        self.grasper = self.grasper or make_grasper("top-down")
        self.ik = self.ik or make_ik("dls")

    @classmethod
    def from_env(cls, robot: Robot, **kw) -> Toolkit:
        return cls(robot, segmenter=kw.pop("segmenter", None) or make_segmenter(),
                   depth=kw.pop("depth", None) or make_depth(), grasper=kw.pop("grasper", None) or make_grasper(),
                   ik=kw.pop("ik", None) or make_ik(robot=robot), **kw)

    @classmethod
    def objects_from_task(cls, task) -> list[KnownObject]:
        """KnownObjects from a tasks.TaskSpec (name, colour, height, footprint)."""
        return [KnownObject(o.name, o.height_m, o.size_m, o.color, o.kind == "cube") for o in task.objects]

    # ------------------------------------------------------------------------------------------- helpers
    def _arm(self, arm: str | None) -> str:
        arm = arm or self.robot.arms[0]
        if arm not in self.robot.arms:
            raise ValueError(f"arm must be one of {list(self.robot.arms)}, got {arm!r}")
        return arm

    def known(self, query: str) -> KnownObject | None:
        q = query.lower()
        return (next((o for o in self.objects if o.name.lower() in q or q in o.name.lower()), None)
                or next((o for o in self.objects if o.color and o.color in q.split()), None))

    def segment_query(self, query: str) -> str:
        """The query a segmenter gets: a known object's colour is added when the query does not name one
        ("cube" -> "red cube"), so colour segmentation works by name and SAM3 gets the hint."""
        info = self.known(query)
        if info and info.color and not ColorSegmenter.color_in(query):
            return f"{info.color} {query}"
        return query

    def masks(self, query: str, cameras: Sequence[str] | None = None) -> list[tuple[str, np.ndarray]]:
        """(camera, best mask) per camera where ``query`` is seen."""
        out, query = [], self.segment_query(query)
        for cam in cameras or self.robot.camera_names:
            found = self._segment(cam, query)
            if found:
                out.append((cam, found[0].mask))
        return out

    # ------------------------------------------------------------------------------------------- info
    def get_robot_info(self) -> dict:
        """The robot: arm names, cameras, conventions, and which tool backends are active."""
        return {"arms": list(self.robot.arms), "cameras": list(self.robot.camera_names),
                "joints_per_arm": 5, "depth_sensor": False,
                "frame": "world metres; table top z = 0; +y away from the arm bases",
                "pose": "5-DoF: tool point (between the fingertips) + pitch_deg (finger angle below horizontal, 90 = "
                        "straight down) + yaw_deg (world yaw of the jaw opening axis, or None = free)",
                "backends": {"segmenter": self.segmenter.name, "depth": self.depth.name if self.depth else None,
                             "grasper": self.grasper.name, "ik": self.ik.name},
                "known_objects": [o.__dict__ for o in self.objects]}

    def get_state(self) -> dict:
        """Joints (rad), tool position (m) and gripper opening (0 closed .. 1 open) of every arm."""
        return {a: {"joints_rad": _r(self.robot.joints(a)), "tool_xyz_m": _r(self.robot.tool_position(a)),
                    "gripper": round(float(self.robot.gripper_opening(a)), 3)} for a in self.robot.arms}

    # ------------------------------------------------------------------------------------------- perception
    def get_image(self, camera: str) -> np.ndarray:
        """Current RGB image of ``camera`` (H, W, 3 uint8)."""
        return self.robot.frame(camera)

    def look(self) -> dict:
        """Move both arms out of the overhead camera's view of the table (do this before locating objects: at
        home the arms hide about half the table). Returns the state afterwards."""
        r = self.robot.clear_view()
        if not r.ok:
            raise ValueError(r.reason)
        return self.get_state()

    def segment(self, camera: str, query: str) -> list[dict]:
        """Objects matching ``query`` in one camera's current image, best first: label, score, centroid_px,
        box_px [u0, v0, u1, v1], area_px. Colour queries ("red cube") work everywhere; open-vocabulary queries
        need the SAM3 segmenter."""
        return [m.summary() for m in self._segment(camera, query)]

    def _segment(self, camera: str, query: str):
        """Segmenter masks with the robot's own pixels removed, when the backend can tell which those are
        (Robot.robot_pixels, optional): a wrist camera always sees its own jaws."""
        rgb = self.robot.frame(camera)
        found = self.segmenter.segment(rgb, query)
        robot_px = getattr(self.robot, "robot_pixels", None)
        if found and callable(robot_px):
            found = without_robot(found, robot_px(camera, (rgb.shape[1], rgb.shape[0])))
        return found

    def pixel_to_3d(self, camera: str, u: float, v: float, height_m: float = 0.0) -> list[float]:
        """World point [x, y, z] where pixel (u, v)'s ray meets the horizontal plane z = height_m."""
        p = self.robot.camera(camera).pixels_to_plane([[float(u), float(v)]], float(height_m))[0]
        if not np.all(np.isfinite(p)):
            raise ValueError("that pixel's ray does not reach the plane")
        return _r(p)

    def locate(self, query: str, height_m: float | None = None, cameras: list[str] | None = None) -> dict:
        """3D position of a table-top object from the RGB cameras (no depth sensor): its mask in every camera that
        sees it is carved against the table plane. ``height_m``: the object's height (known objects fill it in;
        else 3 cm is assumed and reported). Returns {"position": [x, y, z] centre (m), "yaw_deg", "size_m":
        [w, l, h], "cameras"}. Raises ValueError if it is not visible: call look() first."""
        info = self.known(query)
        h = float(height_m if height_m is not None else (info.height_m if info else DEFAULT_HEIGHT_M))
        views = [(self.robot.camera(c), m) for c, m in self.masks(query, cameras)]
        loc = localize(views, height_m=h, expected_size_m=info.size_m if info else None,
                       square=bool(info and info.square))
        if not loc.ok:
            raise ValueError(f"cannot locate {query!r}: {loc.reason}")
        out = {"position": _r(loc.position), "yaw_deg": round(float(loc.yaw_deg or 0.0), 1),
               "size_m": _r(loc.extents_m), "cameras": list(loc.views)}
        if height_m is None and info is None:
            out["note"] = f"height unknown: assumed {DEFAULT_HEIGHT_M} m"
        return out

    def object_points(self, query: str, height_m: float | None = None, cameras: list[str] | None = None,
                      arm: str | None = None) -> dict:
        """World point cloud of an object. Without a depth model: the carved volume (no motion). With one (Depth
        Anything 3): the object is carved first for an estimate, then ``arm`` (default: the arm whose base is
        nearer) hovers its wrist camera over it at 5 points and the posed views give a metric cloud of the object
        and its surroundings; this MOVES THE ARM. Returns {"target": (N, 3), "scene": (M, 3) or None,
        "view_pose": 4x4 OpenCV camera pose or None, "source": "depth" | "carving"}."""
        info = self.known(query)
        h = float(height_m if height_m is not None else (info.height_m if info else DEFAULT_HEIGHT_M))
        views = [(self.robot.camera(c), m) for c, m in self.masks(query, cameras)]
        loc = localize(views, height_m=h, expected_size_m=info.size_m if info else None,
                       square=bool(info and info.square))
        if not loc.ok:
            raise ValueError(f"cannot see {query!r}: {loc.reason}")
        if self.depth is None:
            return {"target": np.asarray(loc.points, float), "scene": None, "view_pose": None, "source": "carving"}
        arm = self._arm(arm) if arm else self.nearest_arm(loc.position)
        dc = wrist_scan_cloud(self.robot, self.depth, arm, loc.position[:2])
        if len(dc.target) < 20:
            return {"target": np.asarray(loc.points, float), "scene": None, "view_pose": None, "source": "carving",
                    "note": f"depth scan saw only {len(dc.target)} object points; using the carved volume"}
        return {"target": dc.target, "scene": dc.scene, "view_pose": dc.best_view.world_from_camera, "source": "depth"}

    def nearest_arm(self, position) -> str:
        """The arm whose shoulder (pan axis) is nearest ``position`` (x, y)."""
        p = np.asarray(position, float)[:2]
        return min(self.robot.arms, key=lambda a: float(np.linalg.norm(self.robot.kinematics(a).pan_axis_xy() - p)))

    # ------------------------------------------------------------------------------------------- grasping
    def plan_grasps(self, query: str, arm: str | None = None, height_m: float | None = None,
                    max_candidates: int = 5) -> list[dict]:
        """Grasps for an object, best first: {"position" (tool point, m), "pitch_deg", "yaw_deg", "width_m",
        "score", "arm"}; pass position/pitch/yaw straight to move_tool. Only grasps the arm (or either arm, when
        ``arm`` is None) can reach are returned. Raises ValueError with the reasons if there are none."""
        arms = (self._arm(arm),) if arm else tuple(self.robot.arms)
        pts = self.object_points(query, height_m, arm=arms[0] if arm else None)
        grasper = self.grasper
        if grasper.needs_depth and pts["source"] != "depth":
            from .grasp import TopDownGrasper
            grasper = TopDownGrasper()          # the learned planner needs a metric cloud; carving gives a footprint
        grasps = grasper.plan(self.robot, pts["target"], scene_points=pts["scene"], arms=arms,
                              view_pose=pts["view_pose"], max_candidates=max(max_candidates * 4, 16))
        ok = [g for g in grasps if g.arm]
        if not ok:
            why = "; ".join(sorted({g.why_not for g in grasps if g.why_not})) or "no candidates"
            raise ValueError(f"no reachable grasp for {query!r} ({grasper.name}, {pts['source']}): {why}")
        return [dict(g.as_dict(), planner=grasper.name, source=pts["source"]) for g in ok[:max_candidates]]

    # ------------------------------------------------------------------------------------------- kinematics
    def solve_ik(self, arm: str, x: float, y: float, z: float, pitch_deg: float = 90.0,
                 yaw_deg: float | None = None) -> dict:
        """Check a 5-DoF target without moving: {"ok", "joints_rad", "position_error_m", "reason"}."""
        res = self.ik.solve(self.robot, self._arm(arm), Pose5D((float(x), float(y), float(z)), float(pitch_deg),
                                                                None if yaw_deg is None else float(yaw_deg)))
        return {"ok": bool(res.ok), "joints_rad": _r(res.q), "position_error_m": round(float(res.position_error_m), 4),
                "reason": res.reason}

    def forward_kinematics(self, arm: str, joints_rad: list[float]) -> dict:
        """Tool pose for given joints: {"position", "pitch_deg", "yaw_deg"}."""
        p = self.robot.kinematics(self._arm(arm)).fk5(np.asarray(joints_rad, float))
        return {"position": _r(p.position), "pitch_deg": round(p.pitch_deg, 1),
                "yaw_deg": None if p.yaw_deg is None else round(p.yaw_deg, 1)}

    # ------------------------------------------------------------------------------------------- motion
    def _done(self, r, what: str) -> dict:
        if not r.ok:
            raise ValueError(f"{what} failed: {r.reason}")
        return {"ok": True, "note": r.reason} if r.reason else {"ok": True}

    def move_tool(self, arm: str, x: float, y: float, z: float, pitch_deg: float = 90.0,
                  yaw_deg: float | None = None) -> dict:
        """Move the tool point (between the fingertips) of ``arm`` in a straight line to (x, y, z) m. 5-DoF:
        ``pitch_deg`` = finger angle below horizontal (90 straight down; 75/60/45 reach further), ``yaw_deg`` =
        world yaw of the jaw opening axis (None = free; for a cube at yaw t use t or t + 90). Raises ValueError
        with the reason if unreachable, refused for safety, or stopped short."""
        arm = self._arm(arm)
        target = Pose5D((float(x), float(y), float(z)), float(pitch_deg), None if yaw_deg is None else float(yaw_deg))
        return self._done(self.robot.move_tool(arm, target), f"move_tool({arm}, {[round(v, 3) for v in (x, y, z)]})")

    def move_joints(self, arm: str, joints_rad: list[float]) -> dict:
        """Move ``arm`` to joint angles (rad, 5 values: pan, lift, elbow, wrist flex, wrist roll)."""
        return self._done(self.robot.move_joints(self._arm(arm), np.asarray(joints_rad, float)), "move_joints")

    def gripper(self, arm: str, opening: float) -> dict:
        """Set the gripper: 0 = closed, 1 = fully open. Returns {"ok", "opening"} with the measured opening; a
        close that stops above ~0.04 has something between the jaws."""
        arm = self._arm(arm)
        r = self.robot.set_gripper(arm, float(opening))
        return {"ok": bool(r.ok), "opening": round(float(self.robot.gripper_opening(arm)), 3),
                **({"note": r.reason} if r.reason else {})}

    def home(self, arm: str) -> dict:
        """Return ``arm`` to its rest posture."""
        return self._done(self.robot.home(self._arm(arm)), "home")

    # ------------------------------------------------------------------------------------------- checking
    def verifier(self):
        """An independent checker of a run's result (tools/verify.py) over this robot's cameras: call snapshot()
        before the first motion and verify(task, claim) at the end. For the HARNESS, not a model tool: the model
        must not grade itself. Jaw gaps are used when the robot offers jaw_gap_m(arm)."""
        from .verify import Verifier

        gap = getattr(self.robot, "jaw_gap_m", None)
        return Verifier(frames=lambda: {c: self.robot.frame(c) for c in self.robot.camera_names},
                        camera=self.robot.camera, view=self.overhead,
                        gaps=(lambda: {a: gap(a) for a in self.robot.arms}) if callable(gap) else None)

    # ------------------------------------------------------------------------------------------- specs
    def specs(self, include: Sequence[str] | None = None, exclude: Sequence[str] = ()) -> list[ToolSpec]:
        """Every tool as a harness-neutral ToolSpec (JSON-friendly arguments and results)."""
        arm = {"type": "string", "enum": list(self.robot.arms)}
        cam = {"type": "string", "enum": list(self.robot.camera_names)}
        num, opt_num = {"type": "number"}, {"type": ["number", "null"]}
        xyz = {"x": num, "y": num, "z": num}
        table = [
            ("get_robot_info", obj(), "info"),
            ("get_state", obj(), "info"),
            ("look", obj(), "robot"),
            ("segment", obj({"camera": cam, "query": {"type": "string"}}, ["camera", "query"]), "perception"),
            ("pixel_to_3d", obj({"camera": cam, "u": num, "v": num, "height_m": dict(num, default=0.0)},
                                ["camera", "u", "v"]), "perception"),
            ("locate", obj({"query": {"type": "string"}, "height_m": dict(opt_num, default=None),
                            "cameras": {"type": ["array", "null"], "items": cam, "default": None}}, ["query"]),
             "perception"),
            ("plan_grasps", obj({"query": {"type": "string"}, "arm": {"type": ["string", "null"], "default": None},
                                 "height_m": dict(opt_num, default=None),
                                 "max_candidates": {"type": "integer", "default": 5}}, ["query"]), "grasping"),
            ("solve_ik", obj({"arm": arm, **xyz, "pitch_deg": dict(num, default=90.0),
                              "yaw_deg": dict(opt_num, default=None)}, ["arm", "x", "y", "z"]), "kinematics"),
            ("forward_kinematics", obj({"arm": arm, "joints_rad": {"type": "array", "items": num}},
                                       ["arm", "joints_rad"]), "kinematics"),
            ("move_tool", obj({"arm": arm, **xyz, "pitch_deg": dict(num, default=90.0),
                               "yaw_deg": dict(opt_num, default=None)}, ["arm", "x", "y", "z"]), "robot"),
            ("move_joints", obj({"arm": arm, "joints_rad": {"type": "array", "items": num}},
                                ["arm", "joints_rad"]), "robot"),
            ("gripper", obj({"arm": arm, "opening": dict(num, minimum=0, maximum=1)}, ["arm", "opening"]), "robot"),
            ("home", obj({"arm": arm}, ["arm"]), "robot"),
        ]
        out = []
        for name, params, group in table:
            if (include is not None and name not in include) or name in exclude:
                continue
            fn = getattr(self, name)
            out.append(ToolSpec(name, describe(fn), params, fn, group))
        return out


def yaw_choices(yaw_deg: float) -> list[float]:
    """The four jaw yaws that grasp a square footprint at ``yaw_deg`` across its faces."""
    return [((yaw_deg + 90.0 * k + 180.0) % 360.0) - 180.0 for k in range(4)]


__all__ = ["Toolkit", "KnownObject", "yaw_choices"]
