"""An AMP ``SimAdapter`` over the calibrated SO-101 twin: AMP's link client drives it one control step at a time.

AMP's ``amp.robots.capgym.client.run_episode(link, adapter, ...)`` calls ``observe()`` (joint state, gripper
readings, end-effector poses, every camera) and then ``apply(action)`` with the robot server's answer: 5 absolute
joint targets and a gripper command (0 open .. 1 closed) per arm. Everything is in AMP's robot-root frame
(``embodiment.T_ROOT_WORLD``).

Cameras are delivered undistorted (AMP's camera model is a pinhole K), with no depth: the real rig has no depth
sensor, so the twin does not hand AMP one either.
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np

from . import embodiment as E

E.ensure_amp()

from amp.robots.capgym.adapter import CameraImage, EnvError, Frame  # noqa: E402

TASK = "so101_free"


class So101TwinAdapter:
    """SimAdapter over a So101Twin built at 1 / control_dt Hz. One task: the given instruction."""

    def __init__(self, twin, instruction: str, *, seed: int | None = 0, episode_length_s: float = 600.0,
                 scene=None, task_success=None):
        """``scene(twin)``: lays out the scene after each reset (default: the twin task's own reset).
        ``task_success(twin) -> bool``: the sim's ground-truth check for the score (default: the twin task's)."""
        if abs(twin.control_dt - E.CONTROL_DT) > 1e-9:
            raise ValueError(f"build the twin with control_hz={round(1 / E.CONTROL_DT)} (AMP's control_dt)")
        self.twin = twin
        self.instruction_text = instruction
        self.seed = seed
        self.episode_length_s = float(episode_length_s)
        self.scene = scene
        self.task_success = task_success
        self.loaded: str | None = None
        self._robot = None
        self._spec = None
        self._views = {}

    # ------------------------------------------------------------------------------------- declaration
    def robot_description(self):
        if self._robot is None:
            m, d = self.twin.model, self.twin.data
            mujoco.mj_forward(m, d)
            self._robot = E.robot_description(m, d)
        return self._robot

    def embodiment(self):
        if self._spec is None:
            desc, meshes = self.robot_description()
            sizes = {c: tuple(self.twin.camera(c).image_size) for c in E.CAMERAS}
            self._spec = E.embodiment(self.twin.model, desc, meshes, camera_size=sizes)
        return self._spec

    def success_checks(self) -> str:
        return "end"

    def tasks(self) -> list[dict]:
        return [{"name": TASK, "instruction": self.instruction_text, "attributes": {},
                 "episode_length_s": self.episode_length_s}]

    def instruction(self) -> str:
        return self.instruction_text

    def load(self, task: str) -> None:
        if task != TASK:
            raise ValueError(f"unknown task {task!r}: this adapter has {TASK!r}")
        self.loaded = task

    def reset(self, episode: int) -> None:
        if self.loaded is None:
            raise RuntimeError("load(task) before reset()")
        seed = None if self.seed is None else int(self.seed) + int(episode)
        self.twin.reset(seed=seed)
        if self.scene is not None:
            self.scene(self.twin)
        mujoco.mj_forward(self.twin.model, self.twin.data)

    def horizon(self) -> int | None:
        return None

    def control_dt(self) -> float:
        return E.CONTROL_DT

    # ------------------------------------------------------------------------------------- the loop
    def observe(self) -> Frame:
        t = self.twin
        m, d = t.model, t.data
        q = np.concatenate([t.q(side) for side in E.SIDES])
        grippers, ee = {}, {}
        for side in E.SIDES:
            hand = f"{side}_hand"
            grippers[hand] = E.gripper01(t.gripper_opening(side))
            b = m.body(f"{side}_gripper").id
            T = np.eye(4)
            T[:3, :3] = d.xmat[b].reshape(3, 3)
            T[:3, 3] = d.xpos[b]
            T = E.world_to_root(T)
            ee[hand] = (T[:3, 3].copy(), E.quat_wxyz(T[:3, :3]))
        cams = {}
        from so101_adapter.depth import undistort

        for name in E.CAMERAS:
            view = undistort(t.camera(name), t.render(name))
            cams[name] = CameraImage(rgb=np.ascontiguousarray(view.rgb), depth=None, K=view.K,
                                     T_root_cam=E.world_to_root(view.world_from_camera))
        return Frame(q=q, grippers=grippers, ee=ee, cameras=cams)

    def apply(self, action: Sequence[float]) -> None:
        a = np.asarray(action, float).reshape(-1)
        if a.shape != (12,):
            raise EnvError(ValueError(f"action must be 12 numbers (5 joints + gripper per arm), got {a.shape}"))
        try:
            for i, side in enumerate(E.SIDES):
                seg = a[6 * i: 6 * i + 6]
                self.twin.command(side, seg[:5], gripper=1.0 - float(np.clip(seg[5], 0.0, 1.0)))
            self.twin.step(1)
        except Exception as exc:
            raise EnvError(exc) from exc

    def success(self) -> tuple[bool, float]:
        check = self.task_success or (lambda tw: tw.task_success())
        try:
            ok = bool(check(self.twin))
        except Exception:
            ok = False
        return ok, float(ok)

    def ended(self) -> bool:
        return False

    def close(self) -> None:
        self.loaded = None

    def release(self) -> None:
        """Free the twin (its renderer) on the calling thread: call it from the thread that rendered."""
        self.twin.close()
