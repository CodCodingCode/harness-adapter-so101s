"""PyRUA-Lean's `robo` for the real two-arm SO-101 (a pyrualean ``RobotBase``).

This file runs INSIDE the sandboxed cell process, next to PyRUA-Lean's own ``ArmToolkit``: it may import only
pyrualean, numpy, PIL and the standard library (no so101_adapter, no MuJoCo, no network). Every primitive is one JSON
line to the bridge over the process's stdout and one reply line back on stdin (``PipeBackend``); the bridge runs it
through ``RealExecutor`` (the same planning and safety checks as every other harness) and answers with a plain dict.

Public methods and their docstrings ARE the API reference Claude reads (pyrualean.prompt.api_reference renders them),
so anything not meant for the policy starts with an underscore. Conventions follow PyRUA-Lean's robots: results are
frozen dataclasses; a refused or impossible motion is a result field (``ok`` False, nothing moved), not an exception;
bad arguments raise ValueError before anything is sent; a service failure raises ToolError.
"""

from __future__ import annotations

import base64
import io
import json
import math
import sys
from dataclasses import dataclass
from typing import Any, ClassVar

from pyrualean._backend import ToolError
from pyrualean._robot import RobotBase

ARMS = ("left", "right")
CAMERAS = ("overhead", "left_wrist", "right_wrist")


# ------------------------------------------------------------------------------------------------ the pipe
class PipeBackend:
    """pyrualean ``Backend`` over the cell process's stdio: the bridge executes, this side only asks.

    ``out`` is the real stdout (cells' print() is redirected by ArmToolkit, so only this writes to it)."""

    def __init__(self, out=None, inp=None):
        self._out = out or sys.__stdout__
        self._in = inp or sys.__stdin__

    def _ask(self, name: str, kwargs: dict) -> Any:
        self._out.write(json.dumps({"call": name, "kwargs": kwargs}) + "\n")
        self._out.flush()
        line = self._in.readline()
        if not line:
            raise SystemExit("bridge closed the pipe")
        reply = json.loads(line)
        if reply.get("aborted"):
            from pyrualean._backend import EpisodeFinished

            raise EpisodeFinished("cancelled")
        if "error" in reply:
            raise ToolError(name, str(reply["error"]))
        return reply.get("result")

    # Backend contract
    def execute_tool(self, name: str, input_dict: dict) -> dict:
        result = self._ask(name, input_dict)
        return result if isinstance(result, dict) else {"value": result}

    def solved(self) -> bool:
        return False                      # a real table: nothing reports success while the run goes on

    def artifact(self, name: str, step: int = -1) -> bytes:
        return base64.b64decode(self._ask("artifact", {"name": name})["b64"])

    def env_steps(self):
        return None

    def cancel(self) -> None:
        pass


# ------------------------------------------------------------------------------------------------ results
@dataclass(frozen=True)
class ArmState:
    """One arm as the bridge knows it.

    commanded_xyz: where the tool point (between the fingertips) was last sent, metres.
    measured_xyz: where the station's encoders put it now (None before the first reading).
    approach_axis: unit vector the fingers point along (from the commanded joints).
    commanded_opening / measured_opening: gripper, 0 = closed, 1 = fully open.  A soft Fin-Ray jaw closed on
        something reads more open than on nothing, but not reliably: judge a grasp from the wrist image.
    enabled: whether this run may move the arm.
    """

    commanded_xyz: tuple[float, float, float]
    measured_xyz: tuple[float, float, float] | None
    approach_axis: tuple[float, float, float]
    commanded_opening: float
    measured_opening: float | None
    enabled: bool


@dataclass(frozen=True)
class State:
    """Both arms: ``state.left`` / ``state.right`` (ArmState), or ``state.arm(name)``."""

    left: ArmState
    right: ArmState

    def arm(self, name: str) -> ArmState:
        return getattr(self, _arm(name))


@dataclass(frozen=True)
class Move:
    """Outcome of ``move_to``, ``move_arms`` and ``home``.

    ok: the motion ran.  False means it was refused and NOTHING moved: ``message`` says why (out of reach, into the
        table, into the other arm, the wrist camera would end up on the inner side, ...).
    message: the planner's report, also when ok: it says when the pitch or jaw yaw was changed to make the move
        possible, when the move slowed or stopped where the arms touch, how long it took.
    arm: "left", "right" or "both".
    target_xyz: the position asked (None for home / move_arms).
    commanded_xyz / measured_xyz: per arm, after the motion ({"left": [x, y, z], ...}; measured may be missing).
    dist_to_target_m: measured tool point to ``target_xyz`` (None without a target or a measurement).
    reached: ok and the measured tool point within 0.01 m of the target (for tip="center" moves).
    """

    ok: bool
    message: str
    arm: str
    target_xyz: tuple[float, float, float] | None
    commanded_xyz: dict
    measured_xyz: dict
    dist_to_target_m: float | None
    reached: bool


@dataclass(frozen=True)
class Gripper:
    """Outcome of ``set_gripper`` / ``set_grippers``.

    ok: the command ran (False: refused, nothing moved, ``message`` says why).
    opening: per arm, measured opening after the command ({"right": 0.04, ...}; missing before a reading).
    """

    ok: bool
    message: str
    opening: dict


@dataclass(frozen=True)
class WorldPoint:
    """A world point, metres: ``xyz``.  From a pixel projected onto the horizontal plane z = height_m (there is no
    depth camera: the height is your assumption, and an error in it shifts x, y along the camera ray)."""

    xyz: tuple[float, float, float]
    camera: str | None
    pixel: tuple[float, float] | None


@dataclass(frozen=True)
class Blob:
    """A coloured region of one camera image: ``centroid_px`` (u, v), ``box_px`` (u0, v0, u1, v1), ``area_px``."""

    centroid_px: tuple[float, float]
    box_px: tuple[int, int, int, int]
    area_px: int


@dataclass(frozen=True)
class Segment:
    """Outcome of ``segment``: SAM3 masks for a description, best first (at most 3).

    candidates: list of dicts with "centre" [x, y, z] where the mask meets the plane z = height_m,
        "footprint_xy_m", "footprint_min_xy", "footprint_max_xy", "pixel_box", "pixels", "sam3_score".
    SAM3 always returns its best guesses, even for things not in view: check ``robo.segment_overlay()``.
    """

    camera: str
    description: str
    plane_z_m: float
    candidates: list


@dataclass(frozen=True)
class Preview:
    """Outcome of ``preview_move``: what move_to WOULD do; nothing moved.

    would_run: move_to would run (False: it would be refused; ``message`` says why).
    report: the planner's full measurement dict (the pose it would reach, clearances in mm from fingertips and hand
        to the table, to the other arm and along the path).  Objects on the table are NOT in the model: compare
        the drawing (``robo.preview_images()``) with the scene.
    """

    would_run: bool
    message: str
    report: dict


# ------------------------------------------------------------------------------------------------ the robot
class So101Robot(RobotBase):
    """Two real SO-101 arms, "left" and "right", each with 5 joints and a two-jaw gripper with soft Fin-Ray fingers.

    World frame, metres: the table top is z = 0; x across the table, +y away from the arm bases.  Cameras
    (640 x 480 RGB): "overhead" (fixed, above and behind the arms), "left_wrist" and "right_wrist" (on the
    grippers).  There is no depth camera.

    Orientation of a move: ``pitch`` is the finger angle below horizontal, degrees (90 = pointing straight down);
    ``yaw`` the world heading of the jaw opening axis, degrees, or None (free).  The jaw axis repeats every 180
    degrees.  Each arm's wrist camera must stay on the OUTER side of its gripper (left arm: left, right arm:
    right): a move may turn the jaw yaw by up to 35 degrees to keep it there and says so.  Every motion is checked
    before it runs (reach, table, the other arm, the arm itself); a refused motion moves nothing.
    """

    NAME: ClassVar[str] = "so101"
    CAMERAS: ClassVar[tuple[str, ...]] = CAMERAS
    IMAGE_ARTIFACTS: ClassVar[dict] = {(c, "high"): c for c in CAMERAS}
    SHOW_RESOLUTION: ClassVar[str] = "high"
    STATEFUL_TOOLS: ClassVar[frozenset] = frozenset({"move_to", "move_arms", "set_gripper", "set_grippers", "home",
                                                     "plan_grasp", "refine"})
    STATE_TOOL: ClassVar[str] = "state"
    ABSENT_MEMBERS: ClassVar[frozenset] = frozenset({"done", "world_map"})
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = ("ok", "message", "would_run")

    OPEN = 1.0
    CLOSED = 0.0

    def __init__(self, backend, *, task: str = "", ledger=None):
        super().__init__(backend, ledger=ledger)
        self._task = task

    # -- observation ---------------------------------------------------------
    @property
    def task(self) -> str:
        """The task, as the person typed it on the station page."""
        return self._task

    @property
    def done(self) -> bool:
        raise AttributeError("nothing reports task success on the real table: there is no robo.done; judge it "
                             "from the images and measurements")

    def _reported_success(self) -> bool:
        return False

    def state(self) -> State:
        """Read both arms now: commanded and measured tool point, gripper openings, which arms are enabled."""
        return self._state_from_envelope(self._readonly("state", {}))

    def image(self, camera: str = "overhead") -> Any:
        """The camera's current image as a numpy uint8 array (480, 640, 3), RGB.  Pixel (u, v): u = column from
        the left, v = row from the top (what ``find_color`` and ``back_project`` use).  Taken after the last
        motion finished.  To LOOK at it yourself, ``robo.show(camera)`` or ``display(array)``."""
        _camera(camera)
        return _decode(self.artifact(camera))

    def find_color(self, camera: str, color: str) -> list[Blob]:
        """Coloured blobs in one camera's current image, largest first (at most 6).

        color: "red", "orange", "yellow", "green", "blue", "purple", "grey" or "dark"."""
        p = self._readonly("find_color", {"camera": _camera(camera), "color": str(color)})
        return [Blob(tuple(b["centroid_px"]), tuple(b["box_px"]), int(b["area_px"])) for b in p.get("blobs", [])]

    def back_project(self, camera: str, u: float, v: float, height_m: float = 0.0) -> WorldPoint:
        """World point where pixel (u, v) of ``camera``'s current image meets the plane z = height_m (table = 0).

        Use the height of the part you see (an object's top, or its mid-height for its centre)."""
        p = self._readonly("back_project", {"camera": _camera(camera), "u": float(u), "v": float(v),
                                            "height_m": float(height_m)})
        return WorldPoint(tuple(p["xyz"]), camera, (float(u), float(v)))

    def locate(self, description: str, height_m: float = 0.0, camera: str = "overhead") -> WorldPoint:
        """Where something is: a vision model points at ``description`` (any words) in the camera's current image
        and that pixel is projected onto the plane z = height_m.  Raises ToolError when it is not visible.
        About 2-4 s; costs a model call."""
        p = self._readonly("locate", {"description": str(description), "height_m": float(height_m),
                                      "camera": _camera(camera)})
        return WorldPoint(tuple(p["xyz"]), camera, None)

    def segment(self, description: str, camera: str = "overhead", height_m: float = 0.01) -> Segment:
        """SAM3 masks for ``description`` (any words: "the marker's cap", "red cube") in one camera's current
        image, projected onto the plane z = height_m.  About 1.5 s.  Raises ToolError when SAM3 finds nothing."""
        p = self._readonly("segment", {"description": str(description), "camera": _camera(camera),
                                       "height_m": float(height_m)})
        return Segment(p["camera"], p["description"], float(p["plane_z_m"]), list(p["candidates"]))

    def segment_overlay(self) -> Any:
        """The image of the last ``segment`` call with its masks drawn (candidate 1 red, 2 blue, 3 yellow), as a
        numpy array: pass it to ``display()`` to check what SAM3 found."""
        return _decode(self.artifact("segment_overlay"))

    def refine(self, arm: str, color: str, height_m: float, near_xy: tuple[float, float] | None = None) -> WorldPoint:
        """Re-measure a coloured object with ``arm``'s wrist camera: the arm MOVES above it and looks down.
        Returns the object's position at z = height_m; ``near_xy`` picks the blob nearest that point."""
        kwargs = {"arm": _arm(arm), "color": str(color), "height_m": float(height_m),
                  "near_xy": None if near_xy is None else list(_floats(near_xy, 2, "near_xy"))}
        p = self._stateful("refine", kwargs, lambda p: p)
        return WorldPoint(tuple(p["xyz"]), f"{arm}_wrist", None)

    def plan_grasp(self, arm: str, near_xy: tuple[float, float], color: str | None = None, method: str = "both",
                   description: str | None = None) -> dict:
        """Grasps from estimated depth.  The arm MOVES: its wrist camera hovers at 5 points ~9 cm above near_xy
        (ending above the centre); Depth Anything 3 on those images, the object cut out by SAM3 (``description``)
        or by ``color``, then Contact-GraspNet ("graspnet") and/or a geometric top-down grasp ("top-down", or
        "both").  Returns a dict: the object's measured centre, size and top height, and per method up to 3
        reachable grasps (position, pitch_deg, yaw_deg, width_m, arm) to pass to move_to.  10-20 s."""
        if method not in ("graspnet", "top-down", "both"):
            raise ValueError("method must be 'graspnet', 'top-down' or 'both'")
        kwargs = {"arm": _arm(arm), "near_xy": list(_floats(near_xy, 2, "near_xy")), "color": color,
                  "method": method, "description": description}
        return self._stateful("plan_grasp", kwargs, lambda p: p)

    # -- motion --------------------------------------------------------------
    def move_to(self, arm: str, xyz: tuple[float, float, float], pitch: float = 90.0, yaw: float | None = None,
                tip: str = "center") -> Move:
        """Move one arm's tool point in a straight line to ``xyz`` (world, metres) and wait until it is there.

        pitch: degrees below horizontal (90 = straight down).  A preference: if it cannot be reached the nearest
            pitch that works is used and ``message`` says which; refused only if no pitch reaches.
        yaw: world heading of the jaw opening axis, degrees, or None (free).
        tip: "center" puts the point between the fingertips at xyz; "moving" puts the motorized jaw's tip there
            (it is shorter than the fixed jaw: for thin or flat things; open only 0.2-0.3 first).
        Near the other arm the move slows and stops where the arms touch (``message`` says so).
        Returns Move: test ``ok``; ``measured_xyz`` is where the encoders put the tool point afterwards."""
        a = _arm(arm)
        x, y, z = _floats(xyz, 3, "xyz")
        if tip not in ("center", "moving"):
            raise ValueError("tip must be 'center' or 'moving'")
        kwargs = {"arm": a, "x": x, "y": y, "z": z, "pitch_deg": _angle(pitch, "pitch") if pitch is not None else 90.0,
                  "yaw_deg": _angle(yaw, "yaw"), "tip": tip}
        return self._stateful("move_to", kwargs, lambda p: _move(p, a, (x, y, z)))

    def move_arms(self, left_xyz: tuple[float, float, float], right_xyz: tuple[float, float, float],
                  left_pitch: float = 90.0, right_pitch: float = 90.0, left_yaw: float | None = None,
                  right_yaw: float | None = None, tip: str = "center") -> Move:
        """Move BOTH arms in one motion: each tool point goes in a straight line to its own target (as move_to),
        and the two start and finish together.  For anything held or moved by both arms at once.  Refused as a
        whole (nothing moves) if either arm cannot make its move or they would collide."""
        lx, ly, lz = _floats(left_xyz, 3, "left_xyz")
        rx, ry, rz = _floats(right_xyz, 3, "right_xyz")
        kwargs = {"left": {"x": lx, "y": ly, "z": lz, "pitch_deg": float(left_pitch), "yaw_deg": _angle(left_yaw, "left_yaw"),
                           "tip": tip},
                  "right": {"x": rx, "y": ry, "z": rz, "pitch_deg": float(right_pitch),
                            "yaw_deg": _angle(right_yaw, "right_yaw"), "tip": tip}}
        return self._stateful("move_arms", kwargs, lambda p: _move(p, "both", None))

    def set_gripper(self, arm: str, opening: float) -> Gripper:
        """Set one gripper: 0 = closed (robo.CLOSED), 1 = fully open (robo.OPEN), or anything between.  A close
        waits until the jaws have closed, so an image taken next shows them.  Whether something is held: look at
        that arm's wrist camera (``robo.show(f"{arm}_wrist")``), not at the opening."""
        o = float(opening)
        if not 0.0 <= o <= 1.0:
            raise ValueError("opening must be in [0, 1]")
        return self._stateful("set_gripper", {"arm": _arm(arm), "opening": o}, _gripper)

    def set_grippers(self, left: float, right: float) -> Gripper:
        """Set BOTH grippers in one motion (they open or close at the same time): 0 = closed, 1 = fully open."""
        lo, ro = float(left), float(right)
        if not (0.0 <= lo <= 1.0 and 0.0 <= ro <= 1.0):
            raise ValueError("openings must be in [0, 1]")
        return self._stateful("set_grippers", {"left": lo, "right": ro}, _gripper)

    def home(self, arm: str) -> Move:
        """Move one arm back to its start pose (joint space)."""
        a = _arm(arm)
        return self._stateful("home", {"arm": a}, lambda p: _move(p, a, None))

    def preview_move(self, arm: str, xyz: tuple[float, float, float], pitch: float = 90.0, yaw: float | None = None,
                     tip: str = "center", opening: float | None = None) -> Preview:
        """Plan move_to exactly as it would run (same IK, fallbacks and safety checks) WITHOUT moving anything,
        and measure the hand at the goal.  ``opening``: also check the gripper set to this there.  The drawing
        (planned hand cyan, current hand orange, path white, target red cross, plus a 3x zoom) comes from
        ``robo.preview_images()``.  1-2 s."""
        x, y, z = _floats(xyz, 3, "xyz")
        kwargs = {"arm": _arm(arm), "x": x, "y": y, "z": z, "pitch_deg": float(pitch), "yaw_deg": _angle(yaw, "yaw"),
                  "tip": tip, "opening": None if opening is None else float(opening)}
        p = self._readonly("preview_move", kwargs)
        return Preview(bool(p.get("would_run")), str(p.get("message", "")), dict(p.get("report") or {}))

    def preview_images(self) -> list:
        """The drawings of the last ``preview_move`` as numpy arrays (pass them to ``display()``)."""
        n = int(self._readonly("preview_count", {}).get("count", 0))
        return [_decode(self.artifact(f"preview_{i}")) for i in range(n)]

    # -- host side -----------------------------------------------------------
    def _state_from_envelope(self, p: dict) -> State:
        arms = {}
        for a in ARMS:
            d = p.get(a) or {}
            arms[a] = ArmState(tuple(d.get("commanded_tool_xyz_m") or (math.nan,) * 3),
                               tuple(d["measured_tool_xyz_m"]) if d.get("measured_tool_xyz_m") else None,
                               tuple(d.get("approach_axis") or (math.nan,) * 3),
                               float(d.get("commanded_gripper", math.nan)),
                               None if d.get("measured_gripper") is None else float(d["measured_gripper"]),
                               bool(d.get("enabled")))
        return State(arms["left"], arms["right"])

    def _summary_dict(self) -> dict:
        s = self._backend.execute_tool("state", {})
        return {a: {k: s.get(a, {}).get(k) for k in ("commanded_tool_xyz_m", "measured_tool_xyz_m",
                                                      "measured_gripper", "enabled")} for a in ARMS}


RESULT_TYPES = (ArmState, State, Move, Gripper, WorldPoint, Blob, Segment, Preview)
So101Robot.RESULT_TYPES = RESULT_TYPES


# ------------------------------------------------------------------------------------------------ helpers
def _move(p: dict, arm: str, target) -> Move:
    measured = dict(p.get("measured_xyz") or {})
    dist = None
    if target is not None and measured.get(arm):
        dist = round(math.dist(target, measured[arm]), 4)
    ok = bool(p.get("ok"))
    return Move(ok, str(p.get("message", "")), arm, target, dict(p.get("commanded_xyz") or {}), measured, dist,
                ok and dist is not None and dist <= 0.01)


def _gripper(p: dict) -> Gripper:
    return Gripper(bool(p.get("ok")), str(p.get("message", "")), dict(p.get("opening") or {}))


def _decode(data: bytes):
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        return np.asarray(img.convert("RGB"))


def _arm(name: Any) -> str:
    if name not in ARMS:
        raise ValueError(f"arm must be 'left' or 'right', got {name!r}")
    return str(name)


def _camera(name: Any) -> str:
    if name not in CAMERAS:
        raise ValueError(f"camera must be one of {CAMERAS}, got {name!r}")
    return str(name)


def _floats(value: Any, n: int, name: str) -> tuple:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be {n} numbers, got {value!r}") from exc
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be {n} finite numbers, got {value!r}")
    return vals


def _angle(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number of degrees or None, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out
