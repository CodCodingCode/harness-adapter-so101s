"""SO-101 twin tasks: language, visible objects, and the host-only success predicate.

Objects carry what an RGB-only perception stack needs (colour, kind, size); the poses stay behind
``object_pose`` for the host. Success mirrors so101_sim.RobotEnv so results compare with its runs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ObjectInfo:
    name: str                 # what programs and planners call it, e.g. "red cube"
    kind: str                 # "cube" | "target"
    color: str                # colour name for segmentation prompts
    size_m: float             # cube edge, or target diameter
    graspable: bool
    height_m: float           # top height above the table when resting


@dataclass(frozen=True)
class TaskSpec:
    name: str
    sim_task: str             # so101_sim.RobotEnv task
    language: str
    objects: tuple[ObjectInfo, ...]
    arms: tuple[str, ...]     # arms the task is meant for ("left" for the RobotEnv tasks)
    _success: Callable = field(repr=False)
    _pose: Callable = field(repr=False)
    _geom_names: dict = field(default_factory=dict, repr=False)

    def success_now(self, twin) -> bool:
        return bool(self._success(twin))

    def object_pose(self, twin, name: str):
        return self._pose(twin, name)

    def object_for_geom(self, model, geom_id: int) -> str | None:
        return self._geom_names.get(model.geom(geom_id).name)

    def object(self, name: str) -> ObjectInfo:
        for obj in self.objects:
            if obj.name == name:
                return obj
        raise KeyError(f"no object {name!r}; objects are {[o.name for o in self.objects]}")

    def describe(self) -> str:
        lines = [f"Task: {self.language}", "Objects:"]
        for o in self.objects:
            extra = f"{o.size_m * 100:.1f} cm {'cube' if o.kind == 'cube' else 'disk'}"
            lines.append(f"  - {o.name} ({extra}{', graspable' if o.graspable else ''})")
        return "\n".join(lines)


def custom_task(name: str, language: str, objects=(), *, arms=("left",), success=None, pose=None,
                geom_names=None) -> TaskSpec:
    """A TaskSpec for props a harness adds itself (the twin's built-in cube/disk hidden)."""
    def no_pose(twin, object_name):
        raise KeyError(f"task {name!r} keeps object poses in its harness layer, not here: {object_name!r}")

    return TaskSpec(name=name, sim_task="pick_place", language=language, objects=tuple(objects), arms=tuple(arms),
                    _success=success or (lambda twin: False), _pose=pose or no_pose,
                    _geom_names=dict(geom_names or {}))


def _cube_half(model) -> float:
    return float(model.geom("cube_geom").size[0])


def _pose_pick_place(twin, name):
    d = twin.data
    if name == "red cube":
        return d.body("cube").xpos.copy(), d.body("cube").xquat.copy()
    if name == "green disk":
        return d.mocap_pos[0].copy(), np.array([1.0, 0, 0, 0])
    raise KeyError(name)


def _success_pick_place(twin) -> bool:
    d, m = twin.data, twin.model
    half = _cube_half(m)
    cube = d.body("cube").xpos
    goal = d.mocap_pos[0].copy()
    goal[2] = half
    # Released: no jaw of either arm touches the cube. (Was: both grippers > 70 % open. The mirror-build Fin-Ray
    # right gripper rests at 25 % open, so "open" no longer means "not holding".)
    released = not twin.jaws_touch(m.geom("cube_geom").id)
    slow = np.linalg.norm(d.joint("cube_joint").qvel[:3]) < 0.05
    return bool(np.linalg.norm(cube - goal) < 0.045 and abs(cube[2] - half) < 0.01 and released and slow)


def _pose_reach(twin, name):
    if name == "green target":
        pos = twin.data.mocap_pos[0].copy()
        pos[2] = 0.07
        return pos, np.array([1.0, 0, 0, 0])
    return _pose_pick_place(twin, name)


def _success_reach(twin) -> bool:
    target, _ = _pose_reach(twin, "green target")
    return bool(np.linalg.norm(twin.arm_state("left").tool_position - target) < 0.025)


TASKS: dict[str, TaskSpec] = {
    "pick_place": TaskSpec(
        name="pick_place",
        sim_task="pick_place",
        language="Place the red cube on the green disk.",
        objects=(
            ObjectInfo("red cube", "cube", "red", 0.032, True, 0.032),
            ObjectInfo("green disk", "target", "green", 0.08, False, 0.002),
        ),
        arms=("left",),
        _success=_success_pick_place,
        _pose=_pose_pick_place,
        _geom_names={"cube_geom": "red cube"},
    ),
    "reach": TaskSpec(
        name="reach",
        sim_task="reach",
        language="Move the left gripper to the green target 7 cm above the green disk.",
        objects=(
            ObjectInfo("green disk", "target", "green", 0.08, False, 0.002),
            ObjectInfo("green target", "target", "green", 0.024, False, 0.07),
        ),
        arms=("left",),
        _success=_success_reach,
        _pose=_pose_reach,
    ),
}
