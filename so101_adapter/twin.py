"""The shared SO-101 backend: the calibrated two-arm MuJoCo twin, driven by joint targets.

Every harness talks to this class and nothing else, so they all see the same rig:

    twin = So101Twin(task="pick_place")
    twin.reset(seed=0)
    twin.command("left", q_target, gripper=1.0)    # radians, gripper 0 closed .. 1 open
    twin.step()                                    # one control tick (1 / control_hz s)
    rgb = twin.render("overhead")                  # RGB only: there is no depth camera
    cam = twin.camera("overhead")                  # calibrated CameraModel for RGB-only 3D

Physics, cameras, lens distortion and servo dynamics come from `so101_sim` (robots/sim). Joint ranges
are narrowed to the real rig's (so101_real_ranges.json) unless real_ranges=False, so a plan that is
valid here is valid on the arms.

Ground truth (``object_pose``, ``task_success``) is for the HOST only: success checks, tests and
SimTracker-style baselines. Harness adapters must not hand it to generated programs.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ._sim_path import import_so101_sim
from .kinematics import ARM_JOINTS, ArmKinematics, IKResult, Pose5D
from .perception import CameraModel
from .tasks import TASKS, TaskSpec
from .grippers import active as _active_gripper
from .grippers.twin_build import installed as real_grippers
from .wrist_mount import real_wrist_mounts

ARMS = ("left", "right")
HOME_Q = np.array([0.0, -0.8, 0.8, 1.57, -0.0487])
# How long a gripper command may take before it counts as stuck (seconds of twin time; waits end when it stops).
# Measured 2026-12-03: free travel 1.3 s (stock and Fin-Ray); the mirrored Fin-Ray opening at home 2.5 s;
# Fin-Ray closing on the 3.2 cm cube 2.3 s, as the blades squeeze.
GRIPPER_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class ArmState:
    q: np.ndarray            # (5,) rad
    qd: np.ndarray           # (5,) rad/s
    gripper: float           # 0 closed .. 1 open (measured)
    tool_position: np.ndarray
    tool_rotation: np.ndarray  # columns: approach, y, jaw axis


class So101Twin:
    def __init__(self, task: str | TaskSpec = "pick_place", *, control_hz: int = 50, real_ranges: bool = True,
                 joint_rate_limit: float = 2.0, camera_rig=None, extra_worldbody: str | None = None,
                 hide_builtin_objects: bool = False, servo_assist: str | None = "gravity+integral",
                 hide_geoms: tuple[str, ...] = (), scene_hook=None):
        """``task``: a name from TASKS or a TaskSpec (harness layers that bring their own objects).
        ``extra_worldbody``: MJCF bodies added to the twin's world (task props, in twin world coordinates).
        ``hide_builtin_objects``: make the twin's own red cube and green disk invisible and intangible,
        for tasks that bring their own props (they would otherwise confuse colour segmentation).
        ``servo_assist``: the twin's servos are fitted to the real ones (kp ~20-27 on lift/elbow, ~0.3 N m
        friction), so a bare joint target sags 5-10 mm at the tool. "gravity" adds the model's gravity
        torque / kp to each target; "gravity+integral" also integrates the remaining joint error (clamped),
        the way a station-side controller would. None = raw servos.
        ``hide_geoms``: further built-in geoms to make invisible and intangible (e.g. the green goal disk).
        ``scene_hook(twin)``: called at the end of every reset, to lay out a custom scene
        (e.g. one seen on the real rig)."""
        if servo_assist not in (None, "gravity", "gravity+integral"):
            raise ValueError("servo_assist must be None, 'gravity' or 'gravity+integral'")
        self.servo_assist = servo_assist
        sim = import_so101_sim()
        from so101_sim.scene import build_model
        from so101_sim.squeeze_env import apply_real_ranges

        if isinstance(task, TaskSpec):
            self.task = task
        elif task in TASKS:
            self.task = TASKS[task]
        else:
            raise ValueError(f"unknown task {task!r}; choose from {sorted(TASKS)}")
        if 500 % control_hz or not 5 <= control_hz <= 500:
            raise ValueError("control_hz must divide 500 (physics runs at 500 Hz)")
        env_cls = sim.RobotEnv
        if extra_worldbody:
            class _WithProps(sim.RobotEnv):
                def _build_model(self, object_shape, object_color, camera_rig):
                    return build_model(object_shape, object_color, camera_rig, extra_worldbody=extra_worldbody)
            env_cls = _WithProps
        # RobotEnv builds the calibrated model and resets the task layout; we step physics ourselves.
        # The real rig's hardware, so contact and IK collision checks see it: the Fin-Ray grippers (right arm mirrored,
        # so101_adapter.grippers: the active profile) and the wrist camera bracket + module (wrist_mount.py).
        with real_grippers(), real_wrist_mounts():
            self.env = env_cls(task=self.task.sim_task, control_mode="joint", control_hz=control_hz,
                               camera_rig=camera_rig, episode_seconds=3600.0)
        self.model, self.data = self.env.model, self.env.data
        if real_ranges:
            apply_real_ranges(self.model)
        if hide_builtin_objects:
            for geom in ("cube_geom", "goal_disk_geom"):
                g = self.model.geom(geom).id
                self.model.geom_rgba[g, 3] = 0.0
                self.model.geom_contype[g] = self.model.geom_conaffinity[g] = 0
            self.model.body_gravcomp[self.model.body("cube").id] = 1.0   # floats in place, out of the way
            self.model.site_rgba[self.model.site("reach_target").id, 3] = 0.0
            self.env._baseline = self.env._snapshot_visuals()           # keep hidden across restore_visuals()
        for geom in hide_geoms:
            g = self.model.geom(geom).id
            self.model.geom_rgba[g, 3] = 0.0
            self.model.geom_contype[g] = self.model.geom_conaffinity[g] = 0
        if hide_geoms:
            self.env._baseline = self.env._snapshot_visuals()
        self.scene_hook = scene_hook
        self.look_arms: tuple[str, ...] = ARMS   # arms skills.look() moves (real scenes: the task arm only)
        self.recording = False
        self.trajectory: list[tuple[float, dict]] = []   # (time, {arm: (joint command (5,), gripper target)})
        self.control_hz = control_hz
        self.control_dt = 1.0 / control_hz
        self._substeps = int(round(self.control_dt / self.model.opt.timestep))
        self.joint_rate_limit = joint_rate_limit
        self.kinematics = {arm: ArmKinematics(self.model, arm) for arm in ARMS}
        self._qpos = {arm: self.kinematics[arm].qpos_ids for arm in ARMS}
        self._dof = {arm: self.model.jnt_dofadr[self.kinematics[arm].joint_ids] for arm in ARMS}
        self._act = {arm: np.array([self.model.actuator(f"{arm}_{j}").id for j in ARM_JOINTS]) for arm in ARMS}
        self._grip_act = {arm: self.model.actuator(f"{arm}_gripper").id for arm in ARMS}
        self._grip_joint = {arm: self.model.joint(f"{arm}_gripper").qposadr[0] for arm in ARMS}
        self._jaw_geoms = {arm: self._collision_geoms(f"{arm}_gripper") | self._collision_geoms(f"{arm}_moving_jaw_so101_v1")
                           for arm in ARMS}
        self._fixed_jaw = {arm: self._collision_geoms(f"{arm}_gripper") for arm in ARMS}
        self._moving_jaw = {arm: self._collision_geoms(f"{arm}_moving_jaw_so101_v1") for arm in ARMS}
        self._targets = {arm: HOME_Q.copy() for arm in ARMS}
        self._cmd = {arm: HOME_Q.copy() for arm in ARMS}          # rate-limited joint command (before assist)
        self._integral = {arm: np.zeros(5) for arm in ARMS}
        self._kp = {arm: self.model.actuator_gainprm[self._act[arm], 0].copy() for arm in ARMS}
        # Where an idle gripper rests (reset, scene setup): fully open, except a mirror-build Fin-Ray gripper, whose
        # moving jaw swings toward its own arm and meets the shoulder past ~35 % open at home (the profile's rest_opening).
        self.rest_opening = {arm: _active_gripper().rest_opening(arm) for arm in ARMS}
        self._grip_targets = dict(self.rest_opening)
        self.ticks = 0
        self._success_ticks = 0

    # ------------------------------------------------------------------ servo assist
    INTEGRAL_GAIN = 4.0        # 1/s
    INTEGRAL_LIMIT = 0.05      # rad

    def servo_ctrl(self, arm: str, target, dt: float) -> np.ndarray:
        """The actuator setpoint that makes ``arm`` settle on joint ``target`` under the current load."""
        target = np.asarray(target, float)
        if self.servo_assist is None:
            return target
        out = target + self.data.qfrc_bias[self._dof[arm]] / self._kp[arm]
        if self.servo_assist == "gravity+integral":
            err = target - self.data.qpos[self._qpos[arm]]
            integ = self._integral[arm]
            integ += self.INTEGRAL_GAIN * dt * err
            integ[np.abs(err) > 0.15] *= 0.5          # large moves: let the trajectory lead, don't wind up
            np.clip(integ, -self.INTEGRAL_LIMIT, self.INTEGRAL_LIMIT, out=integ)
            out = out + integ
        lo, hi = self.model.actuator_ctrlrange[self._act[arm]].T
        return np.clip(out, lo - self.INTEGRAL_LIMIT - 0.05, hi + self.INTEGRAL_LIMIT + 0.05)

    def reset_servo_assist(self, arm: str | None = None) -> None:
        for a in (ARMS if arm is None else (arm,)):
            self._integral[a][:] = 0.0

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: int | None = None, *, randomize: bool = True, placement: str = "small") -> None:
        self.env.reset(seed=seed, options={"randomize": randomize, "placement_range": placement})
        for arm in ARMS:
            self._targets[arm] = self.data.ctrl[self._act[arm]].copy()
            self._cmd[arm] = self._targets[arm].copy()
            self._set_gripper_state(arm, self.rest_opening[arm])
        mujoco.mj_forward(self.model, self.data)
        self.reset_servo_assist()
        if self.scene_hook is not None:
            self.scene_hook(self)
        self.trajectory = []

    # ------------------------------------------------------------------ scene setup (custom layouts, mirroring real joints)
    def set_arm_joints(self, arm: str, q, gripper: float | None = None) -> None:
        """Teleport an arm to joint angles q (rad) and hold them there (scene setup, not a motion). ``gripper``
        defaults to the arm's rest opening."""
        self._check(arm)
        q = np.clip(np.asarray(q, float), *self.joint_limits(arm).T)
        self.data.qpos[self._qpos[arm]] = q
        self.data.qvel[self._dof[arm]] = 0.0
        self.data.ctrl[self._act[arm]] = q
        self._targets[arm], self._cmd[arm] = q.copy(), q.copy()
        self._set_gripper_state(arm, self.rest_opening[arm] if gripper is None else gripper)
        mujoco.mj_forward(self.model, self.data)

    def _set_gripper_state(self, arm: str, opening: float) -> None:
        lo, hi = self.model.actuator_ctrlrange[self._grip_act[arm]]
        self.data.qpos[self._grip_joint[arm]] = self.data.ctrl[self._grip_act[arm]] = lo + opening * (hi - lo)
        self.data.qvel[self.model.joint(f"{arm}_gripper").dofadr[0]] = 0.0
        self._grip_targets[arm] = opening

    def jaws_touch(self, geom_id: int, arms=ARMS) -> bool:
        """Is geom ``geom_id`` in contact with either jaw of any of ``arms``?"""
        jaws = set().union(*(self._jaw_geoms[a] for a in arms))
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == geom_id and c.geom2 in jaws) or (c.geom2 == geom_id and c.geom1 in jaws):
                return True
        return False

    def place_free_body(self, body: str, position, yaw_deg: float = 0.0) -> None:
        """Teleport a free-jointed body (e.g. the cube) to a resting pose."""
        jid = self.model.body_jntadr[self.model.body(body).id]
        adr = self.model.jnt_qposadr[jid]
        half = np.radians(yaw_deg) / 2
        self.data.qpos[adr:adr + 7] = np.r_[np.asarray(position, float), np.cos(half), 0.0, 0.0, np.sin(half)]
        self.data.qvel[self.model.jnt_dofadr[jid]:self.model.jnt_dofadr[jid] + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.ticks = 0
        self._success_ticks = 0

    def close(self) -> None:
        self.env.close()

    @property
    def time(self) -> float:
        return float(self.data.time)

    # ------------------------------------------------------------------ state
    def arm_state(self, arm: str) -> ArmState:
        self._check(arm)
        pos, rot = self.data.site_xpos[self.kinematics[arm].site_id].copy(), \
            self.data.site_xmat[self.kinematics[arm].site_id].reshape(3, 3).copy()
        return ArmState(self.data.qpos[self._qpos[arm]].copy(), self.data.qvel[self._dof[arm]].copy(),
                        self.gripper_opening(arm), pos, rot)

    def q(self, arm: str) -> np.ndarray:
        return self.data.qpos[self._qpos[arm]].copy()

    def gripper_opening(self, arm: str) -> float:
        lo, hi = self.model.actuator_ctrlrange[self._grip_act[arm]]
        return float(np.clip((self.data.qpos[self._grip_joint[arm]] - lo) / (hi - lo), 0.0, 1.0))

    def gripper_angle(self, arm: str) -> float:
        return float(self.data.qpos[self._grip_joint[arm]])

    def joint_limits(self, arm: str) -> np.ndarray:
        return self.kinematics[arm].limits

    def joint_names(self, arm: str) -> tuple[str, ...]:
        return ARM_JOINTS

    # ------------------------------------------------------------------ control
    def command(self, arm: str, q_target=None, gripper: float | None = None) -> None:
        """Set an arm's joint target (radians, clipped to limits) and/or gripper (0 closed .. 1 open)."""
        self._check(arm)
        if q_target is not None:
            q_target = np.asarray(q_target, dtype=float).reshape(5)
            if not np.isfinite(q_target).all():
                raise ValueError("q_target must be finite")
            lo, hi = self.joint_limits(arm).T
            self._targets[arm] = np.clip(q_target, lo, hi)
        if gripper is not None:
            if not np.isfinite(gripper):
                raise ValueError("gripper must be finite")
            self._grip_targets[arm] = float(np.clip(gripper, 0.0, 1.0))

    def step(self, ticks: int = 1) -> None:
        """Advance ``ticks`` control periods. Joint targets are rate limited like the real servos."""
        limit = self.joint_rate_limit * self.control_dt
        for _ in range(int(ticks)):
            for arm in ARMS:
                self._cmd[arm] = self._cmd[arm] + np.clip(self._targets[arm] - self._cmd[arm], -limit, limit)
                self.data.ctrl[self._act[arm]] = self.servo_ctrl(arm, self._cmd[arm], self.control_dt)
                lo, hi = self.model.actuator_ctrlrange[self._grip_act[arm]]
                self.data.ctrl[self._grip_act[arm]] = lo + self._grip_targets[arm] * (hi - lo)
            for _ in range(self._substeps):
                mujoco.mj_step(self.model, self.data)
            if not np.isfinite(self.data.qpos).all():
                raise RuntimeError("MuJoCo state became non-finite; reset the twin")
            self.ticks += 1
            if self.recording:
                self.trajectory.append((self.time, {a: (self._cmd[a].copy(), self._grip_targets[a]) for a in ARMS}))
            self._success_ticks = self._success_ticks + 1 if self.task.success_now(self) else 0

    def move_joints(self, arm: str, q_target, *, tolerance: float = 0.02, max_ticks: int = 400,
                    gripper: float | None = None) -> tuple[bool, int]:
        """Servo to a joint target until within ``tolerance`` rad (all joints) and nearly still."""
        self.command(arm, q_target, gripper)
        target = self._targets[arm]
        for tick in range(1, max_ticks + 1):
            self.step()
            if np.max(np.abs(self.q(arm) - target)) < tolerance and np.max(np.abs(self.data.qvel[self._dof[arm]])) < 0.2:
                return True, tick
        return False, max_ticks

    def set_gripper(self, arm: str, opening: float, *, max_ticks: int | None = None) -> tuple[bool, int]:
        """Drive the gripper and wait until it stops (closing on an object stops early: that's a grasp)."""
        self.command(arm, gripper=opening)
        max_ticks = max_ticks or int(GRIPPER_TIMEOUT_S * self.control_hz)
        previous = self.gripper_angle(arm)
        still = 0
        for tick in range(1, max_ticks + 1):
            self.step()
            angle = self.gripper_angle(arm)
            still = still + 1 if abs(angle - previous) < 2e-3 else 0
            previous = angle
            if still >= max(3, self.control_hz // 10):
                return True, tick
        return False, max_ticks

    # ------------------------------------------------------------------ kinematics
    def solve_ik(self, arm: str, target: Pose5D, q_init=None, **kw) -> IKResult:
        return self.kinematics[arm].solve(target, self.q(arm) if q_init is None else q_init, **kw)

    def jaw_collisions(self, arm: str, q, opening: float) -> list[str]:
        """What ``arm``'s gripper (jaws, blades, wrist camera: the gripper body's subtree) would touch with the arm
        at joints ``q`` and the gripper at ``opening``, everything else as it is now: the robot's own links, the
        other arm, the table, fixed props (a box). Loose objects (free joints, like the cube) are left out: a grasp
        is meant to touch them. Checked on a scratch copy of the state, so the twin does not move. Examples
        (2026-12-03): the mirrored Fin-Ray jaw, opened wide with the arm folded near its base, hits its own
        shoulder; closing on a cube 4 cm from the grey box, its blade tip swings down onto the box wall (11-17 N)
        and levers the whole arm 3.6 cm."""
        if not hasattr(self, "_scratch"):
            self._scratch = mujoco.MjData(self.model)
            self._grip_subtree = {}
        m, d = self.model, self._scratch
        if arm not in self._grip_subtree:
            root = m.body(f"{arm}_gripper").id
            bodies = {b for b in range(m.nbody) if self._has_ancestor(b, root)}
            self._grip_subtree[arm] = bodies
        bodies = self._grip_subtree[arm]
        d.qpos[:], d.qvel[:] = self.data.qpos, 0.0
        if self.model.nmocap:
            d.mocap_pos[:], d.mocap_quat[:] = self.data.mocap_pos, self.data.mocap_quat
        d.qpos[self._qpos[arm]] = np.asarray(q, float)
        lo, hi = m.actuator_ctrlrange[self._grip_act[arm]]
        d.qpos[self._grip_joint[arm]] = lo + float(np.clip(opening, 0.0, 1.0)) * (hi - lo)
        mujoco.mj_forward(m, d)
        hits = set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 in bodies) == (b2 in bodies):
                continue                                   # inside the gripper, or not involving it
            other_geom, other_body = (c.geom2, b2) if b1 in bodies else (c.geom1, b1)
            if m.body_jntadr[other_body] >= 0 and m.jnt_type[m.body_jntadr[other_body]] == mujoco.mjtJoint.mjJNT_FREE:
                continue                                   # a loose object: grasps touch those
            hits.add(m.body(other_body).name or "table")
        return sorted(hits)

    def _has_ancestor(self, body: int, root: int) -> bool:
        while body > 0:
            if body == root:
                return True
            body = int(self.model.body_parentid[body])
        return False

    # ------------------------------------------------------------------ cameras (RGB only)
    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(self.env.camera_names)

    def render(self, camera: str = "overhead") -> np.ndarray:
        """Native-resolution RGB with the real lens distortion, as the physical camera delivers it."""
        return self.env.render_camera(camera, native=True)

    def camera(self, camera: str) -> CameraModel:
        """Calibrated model at the current state (wrist cameras move with the arm)."""
        return CameraModel.from_metadata(camera, self.env.camera_calibration(camera))

    # ------------------------------------------------------------------ contacts
    def _collision_geoms(self, body: str) -> set[int]:
        bid = self.model.body(body).id
        return {i for i in range(self.model.ngeom)
                if self.model.geom_bodyid[i] == bid and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])}

    def held_object(self, arm: str) -> str | None:
        """An object touched by both jaws of ``arm`` (contact-based, like the real gripper current check)."""
        touching: dict[str, set[str]] = {}
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for jaw_geom, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if jaw_geom in self._fixed_jaw[arm]:
                    side = "fixed"
                elif jaw_geom in self._moving_jaw[arm]:
                    side = "moving"
                else:
                    continue
                name = self.task.object_for_geom(self.model, other)
                if name:
                    touching.setdefault(name, set()).add(side)
        for name, sides in touching.items():
            if sides == {"fixed", "moving"}:
                return name
        return None

    # ------------------------------------------------------------------ HOST-ONLY ground truth
    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Ground-truth (position, quaternion wxyz). Host-only: never expose to generated code."""
        return self.task.object_pose(self, name)

    def task_success(self) -> bool:
        """Task predicate held for 0.25 s (host-only)."""
        return self._success_ticks >= max(1, int(round(0.25 * self.control_hz)))

    def _check(self, arm: str) -> None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
