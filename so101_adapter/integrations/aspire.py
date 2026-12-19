"""NVIDIA ASPIRE (cap_harness) on the SO-101 twin: a fourth benchmark, ``so101``, 5-DoF and RGB-only.

Plugs into ASPIRE through its own boundaries (EnvironmentAdapter, IK/grasp/segmentation providers)
plus a small additive patch (patches/aspire-so101.patch) that registers the embodiment. Generated
programs use the same shared tools as on LIBERO; what is SO-101-specific:

- Arms: ``primary`` = left, ``secondary`` = right. Joints: 5 per arm (pan, lift, elbow, wrist flex,
  wrist roll). Frame: ``world`` (table top z = 0) for robot state, cameras and point clouds.
- Cameras: ``overhead``, ``left_wrist``, ``right_wrist``; RGB only. ``depth_m`` is all zeros (no
  sensor). ``mask_to_point_cloud``/``localize_object`` still work: the adapter's ``project_mask_rgb``
  hook carves the object from the mask and the table plane (perception.localize), using the task's
  known object height.
- Poses are 5-DoF. ``solve_ik``/``move_to_pose`` accept a Pose only when its approach axis lies in
  the arm's vertical plane (or points straight down); otherwise IK_UNREACHABLE explains why.
  ``so101.grasp_pose(position, yaw_deg, pitch_deg)`` builds a reachable Pose.
- Grasps: backend ``so101-top-down`` (Contact-GraspNet needs depth), 5-DoF candidates from the
  carved footprint.
- ``so101.look()`` swings the arms out of the overhead camera's view (at home they hide half the table).
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field

import mujoco
import numpy as np

from ..kinematics import ARM_JOINTS, Pose5D, matrix_from_pose5d
from ..perception import localize
from ..skills import LOOK_Q
from ..tasks import TASKS
from ..tools import (ColorSegmenter, DlsIK, PyrokiIK, TopDownGrasper, TwinRobot, make_grasper, make_segmenter,
                     pyroki_available, to_pose5d)
from ..tools.segment import without_robot
from ..tools.grasp import PREGRASP_M
from ..twin import GRIPPER_TIMEOUT_S, HOME_Q, So101Twin

EMBODIMENT = "so101"
SUITE = "so101"
BASE_FRAME = "world"
ARM_ALIASES = {"primary": "left", "secondary": "right"}
TASK_ORDER = ("pick_place", "reach")
GRASP_BACKEND = "so101-top-down"
IK_SOLVER = "so101"
TRAJECTORY_JOINT_TOLERANCE_RAD = 0.02
SETTLE_TICKS = 60
PUBLIC_TOOL_NAMES = frozenset({"so101.get_task_metadata", "so101.get_controller_metadata",
                               "so101.grasp_pose", "so101.look"})


def _cap():
    try:
        from cap_harness import contracts
        from cap_harness.errors import ApiError, ErrorCode
    except ImportError as exc:
        raise ImportError("cap_harness (ASPIRE) is not importable: install harness/ASPIRE") from exc
    if "so101" not in contracts.JOINT_DIMENSIONS:
        raise RuntimeError("ASPIRE is missing the so101 patch: run harness-adapter-so101s/patches/apply_aspire.sh")
    return contracts, ApiError, ErrorCode


def _quat(rot) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(rot, float).reshape(-1))
    return q


def _rot(quat) -> np.ndarray:
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, np.asarray(quat, float))
    return r.reshape(3, 3)


# ---------------------------------------------------------------------------------------------------- tasks
@dataclass(frozen=True)
class So101TaskMetadata:
    suite_name: str
    task_id: int
    task_name: str
    language: str
    horizon: int
    family: str = "so101_twin"
    objects: tuple = field(default_factory=tuple)

    @property
    def task_ref(self) -> str:
        return f"{self.suite_name}/{self.task_id}"

    def to_manifest_record(self) -> dict:
        return {"suite": self.suite_name, "task_id": self.task_id, "task_name": self.task_name,
                "language": self.language, "horizon": self.horizon, "family": self.family,
                "objects": [o.__dict__ for o in self.objects]}


class So101TaskRegistry:
    """suite ``so101``: task 0 = pick_place, 1 = reach (the twin's tasks)."""

    horizons = {"pick_place": 2400, "reach": 600}   # control ticks at 20 Hz: 120 s / 30 s

    def resolve(self, suite, task_id=None) -> So101TaskMetadata:
        if isinstance(suite, So101TaskMetadata):
            return suite
        if isinstance(suite, tuple):
            suite, task_id = suite
        if suite not in (SUITE, None):
            raise ValueError(f"unknown so101 suite {suite!r}; the suite is {SUITE!r}")
        name = TASK_ORDER[int(task_id)] if isinstance(task_id, int) or str(task_id).isdigit() else str(task_id)
        if name not in TASKS:
            raise ValueError(f"unknown so101 task {task_id!r}; tasks: {list(enumerate(TASK_ORDER))}")
        spec = TASKS[name]
        return So101TaskMetadata(SUITE, TASK_ORDER.index(name), name, spec.language, self.horizons[name],
                                 objects=spec.objects)

    def tasks(self) -> list[So101TaskMetadata]:
        return [self.resolve(SUITE, i) for i in range(len(TASK_ORDER))]


# ---------------------------------------------------------------------------------------------------- adapter
class So101AspireAdapter:
    """EnvironmentAdapter for the SO-101 twin (both arms; 20 Hz joint-position control)."""

    embodiment = EMBODIMENT

    def __init__(self, *, registry=None, run_observer=None, camera_width: int | None = None,
                 camera_height: int | None = None, horizon: int | None = None, control_frequency: float = 20.0,
                 placement: str = "wide", twin_factory=None, metadata: So101TaskMetadata | None = None,
                 primary_arm: str = "left", **_ignored):
        """``twin_factory(control_hz)``: build the twin yourself (e.g. a real-rig scene) instead
        of a registry task; pass its ``metadata`` too. ``primary_arm``: which side ``primary`` means."""
        self.contracts, self.ApiError, self.ErrorCode = _cap()
        self.registry = registry or So101TaskRegistry()
        self._run_observer = run_observer
        self.control_frequency = float(control_frequency)
        self.control_period_s = 1.0 / self.control_frequency
        self.horizon = horizon
        self.placement = placement
        self.twin: So101Twin | None = None
        self.metadata: So101TaskMetadata | None = None
        self._steps = 0
        self.success_observed_step: int | None = None
        self.twin_factory, self.fixed_metadata = twin_factory, metadata
        other = "right" if primary_arm == "left" else "left"
        self.arm_aliases = {"primary": primary_arm, "secondary": other}

    # ---- lifecycle
    def reset(self, task_ref, seed: int):
        if self.fixed_metadata is not None:
            metadata = self.fixed_metadata
        else:
            metadata = self.registry.resolve(task_ref) if not isinstance(task_ref, So101TaskMetadata) else task_ref
        if self.twin is None or self.metadata is None or self.metadata.task_name != metadata.task_name:
            if self.twin is not None:
                self.twin.close()
            hz = int(round(self.control_frequency * 5))
            self.twin = self.twin_factory(hz) if self.twin_factory else So101Twin(metadata.task_name, control_hz=hz)
        self.metadata = metadata
        self.horizon = self.horizon or metadata.horizon
        self.twin.reset(seed=int(seed), placement=self.placement)
        self._steps = 0
        self.success_observed_step = None
        observation = self.get_observation()
        if self._run_observer is not None:
            self._run_observer.on_reset(observation, metadata.to_manifest_record())
        return observation

    def close(self) -> None:
        if self.twin is not None:
            self.twin.close()
            self.twin = None

    @property
    def native_env(self):
        return self.twin

    @property
    def robot(self) -> TwinRobot:
        """The twin as a toolkit Robot (so101_adapter.tools): what every provider below works through."""
        if getattr(self, "_robot", None) is None or self._robot.twin is not self.twin:
            self._robot = TwinRobot(self.twin)
        return self._robot

    # ---- reads
    def _arm(self, alias: str) -> str:
        if alias in self.arm_aliases:
            return self.arm_aliases[alias]
        if alias in self.arm_aliases.values():
            return alias
        raise ValueError(f"arm must be one of {sorted(self.arm_aliases)}")

    def get_task_context(self):
        c = self.contracts
        m = self.metadata
        return c.TaskContext(suite=m.suite_name, task_id=m.task_id, task_name=m.task_name, language=m.language,
                             family=m.family, metadata={"objects": [o.name for o in m.objects],
                                                        "object_colors": {o.name: o.color for o in m.objects}})

    def get_robot_state(self):
        c = self.contracts
        tw = self.twin
        joints, vels, poses, grippers, names = {}, {}, {}, {}, {}
        for alias, arm in self.arm_aliases.items():
            st = tw.arm_state(arm)
            joints[alias], vels[alias] = st.q, st.qd
            poses[alias] = c.Pose(st.tool_position, _quat(st.tool_rotation), BASE_FRAME)
            grippers[alias] = st.gripper
            names[alias] = ARM_JOINTS
        return c.RobotState(joint_positions=joints, joint_velocities=vels, end_effector_poses=poses,
                            gripper_positions=grippers, base_frame=BASE_FRAME, joint_names=names,
                            timestamp_s=tw.time, embodiment=EMBODIMENT)

    def _camera_observation(self, name: str):
        c = self.contracts
        cam = self.twin.camera(name)
        rgb = self.twin.render(name)
        pose = c.Pose(cam.world_from_camera[:3, 3], _quat(cam.world_from_camera[:3, :3]), BASE_FRAME)
        return c.CameraObservation(rgb=rgb, depth_m=np.zeros(rgb.shape[:2]), intrinsics=cam.K, frame=name,
                                   camera_pose=pose, timestamp_s=self.twin.time)

    def get_observation(self):
        c = self.contracts
        cameras = {name: self._camera_observation(name) for name in self.twin.camera_names}
        return c.Observation(cameras=cameras, robot_state=self.get_robot_state(),
                             task_context=self.get_task_context(), timestamp_s=self.twin.time)

    # ---- control
    @property
    def action_bounds(self):
        lo = np.concatenate([self.twin.joint_limits(self.arm_aliases[a])[:, 0] for a in self.arm_aliases])
        hi = np.concatenate([self.twin.joint_limits(self.arm_aliases[a])[:, 1] for a in self.arm_aliases])
        return lo, hi

    def step(self, action):
        c = self.contracts
        if self._run_observer is not None:
            self._run_observer.before_step(action)
        try:
            for alias, command in action.arms.items():
                if command.mode != "joint_position":
                    raise ValueError("SO-101 accepts joint_position commands only")
                self.twin.command(self._arm(alias), np.asarray(command.target, float), command.gripper_position)
            self.twin.step(int(round(self.control_period_s * self.twin.control_hz)))
            self._steps += 1
            if self.success_observed_step is None and self.twin.task_success():
                self.success_observed_step = self._steps
            truncated = bool(self.horizon and self._steps >= self.horizon)
            result = c.StepResult(ok=True, observation=self.get_observation(), terminated=False, truncated=truncated)
        except ValueError as exc:
            result = c.StepResult(ok=False, error=self.ApiError(self.ErrorCode.INVALID_REQUEST, str(exc)))
        if self._run_observer is not None:
            self._run_observer.after_step(action, result)
        return result

    def native_step(self, action):
        return self.step(action)

    def _joint_action(self, targets: Mapping[str, np.ndarray], grippers: Mapping[str, float | None] | None = None):
        c = self.contracts
        grippers = grippers or {}
        return c.RobotAction(arms={alias: c.ArmCommand(mode="joint_position", target=np.asarray(q, float),
                                                       gripper_position=grippers.get(alias), embodiment=EMBODIMENT)
                                   for alias, q in targets.items()})

    def execute_trajectory(self, trajectory):
        c = self.contracts
        synchronized = isinstance(trajectory, c.SynchronizedTrajectory)
        if not synchronized and not isinstance(trajectory, c.Trajectory):
            raise ValueError("trajectory must be a Trajectory or SynchronizedTrajectory")
        if trajectory.embodiment != EMBODIMENT:
            raise ValueError(f"trajectory embodiment {trajectory.embodiment!r} does not match 'so101'")
        if not np.isclose(trajectory.dt_s, self.control_period_s, rtol=0.0, atol=1e-9):
            raise ValueError(f"trajectory dt_s must equal the SO-101 control period {self.control_period_s}")
        state = self.get_robot_state()
        if synchronized:
            arms = tuple(trajectory.joint_positions)
            waypoints = {a: np.asarray(trajectory.joint_positions[a]) for a in arms}
            grips = {a: None if trajectory.gripper_positions is None else trajectory.gripper_positions[a] for a in arms}
        else:
            arms = (trajectory.arm,)
            waypoints = {trajectory.arm: np.asarray(trajectory.joint_positions)}
            grips = {trajectory.arm: trajectory.gripper_positions}
        start_error = max(float(np.max(np.abs(trajectory.expected_start.joint_positions[a] - state.joint_positions[a])))
                          for a in arms)
        if start_error > 0.05:
            return c.ExecutionResult(ok=False, steps_executed=0, error=self.ApiError(
                self.ErrorCode.STALE_PLAN, "trajectory start no longer matches measured robot state",
                details={"joint_error_rad": start_error, "tolerance": 0.05}))
        count = len(next(iter(waypoints.values())))
        steps, result = 0, None
        for i in range(count):
            result = self.step(self._joint_action({a: waypoints[a][i] for a in arms},
                                                  {a: None if grips[a] is None else float(grips[a][i]) for a in arms}))
            if not result.ok:
                return c.ExecutionResult(ok=False, steps_executed=steps, error=result.error,
                                         diagnostics={"failed_waypoint": i})
            steps += 1
            if result.truncated:
                break
        final = {a: waypoints[a][-1] for a in arms}

        def error(obs):
            return max(float(np.max(np.abs(obs.robot_state.joint_positions[a] - final[a]))) for a in arms)

        err = error(result.observation)
        settle = 0
        while err > TRAJECTORY_JOINT_TOLERANCE_RAD and settle < SETTLE_TICKS and not result.truncated:
            result = self.step(self._joint_action(final))
            steps += 1
            settle += 1
            err = error(result.observation)
        errors = {a: float(np.max(np.abs(result.observation.robot_state.joint_positions[a] - final[a]))) for a in arms}
        if result.truncated:
            return c.ExecutionResult(ok=False, steps_executed=steps, final_observation=result.observation,
                                     truncated=True, error=self.ApiError(self.ErrorCode.TRUNCATED, "episode horizon reached"),
                                     final_errors=errors)
        if err > TRAJECTORY_JOINT_TOLERANCE_RAD:
            return c.ExecutionResult(ok=False, steps_executed=steps, final_observation=result.observation,
                                     error=self.ApiError(self.ErrorCode.TIMEOUT, "final waypoint did not converge "
                                                         "(blocked by contact, or outside the servo's reach)",
                                                         details={"joint_error_rad": err}),
                                     final_errors=errors)
        return c.ExecutionResult(ok=True, steps_executed=steps, status="success",
                                 final_observation=result.observation, final_errors=errors)

    def _gripper_until_still(self, targets: Mapping[str, float], max_ticks: int):
        c = self.contracts
        holds = {a: self.get_robot_state().joint_positions[a] for a in targets}
        previous = {a: self.twin.gripper_opening(self._arm(a)) for a in targets}
        still, steps, result = 0, 0, None
        for _ in range(max_ticks):
            result = self.step(self._joint_action(holds, dict(targets)))
            steps += 1
            now = {a: self.twin.gripper_opening(self._arm(a)) for a in targets}
            still = still + 1 if all(abs(now[a] - previous[a]) < 2e-3 for a in targets) else 0
            previous = now
            if still >= 3 or result.truncated:
                break
        openings = {a: self.twin.gripper_opening(self._arm(a)) for a in targets}
        stalled = {a: targets[a] <= 0.05 and openings[a] > 0.04 for a in targets}
        ok = bool(result and result.ok and still >= 3)
        error = None
        if not ok:
            # ExecutionResult refuses ok=False without an error; ASPIRE then never records the new gripper target,
            # and the next move_to_pose re-commands the old one (a close was undone mid-grasp this way, 2026-12-03).
            error = (result.error if result is not None and result.error is not None else self.ApiError(
                self.ErrorCode.TRUNCATED if result is not None and result.truncated else self.ErrorCode.TIMEOUT,
                f"gripper still moving after {steps} ticks; openings now "
                + ", ".join(f"{a} {o:.2f}" for a, o in openings.items()),
                details={"gripper_openings": openings}))
        return c.ExecutionResult(ok=ok, steps_executed=steps, status="success" if ok else "timeout",
                                 final_observation=result.observation if result else None,
                                 truncated=bool(result and result.truncated), error=error,
                                 diagnostics={"gripper_openings": openings,
                                              # Closing that stops short of shut means something is between
                                              # the jaws: what the real servo's stall tells you.
                                              "object_between_jaws": stalled})

    def set_gripper(self, position: float, *, arm: str = "primary"):
        if not 0.0 <= float(position) <= 1.0:
            raise ValueError("gripper position must be in [0, 1] (0 closed, 1 open)")
        return self._gripper_until_still({arm: float(position)},
                                         max_ticks=int(math.ceil(GRIPPER_TIMEOUT_S * self.control_frequency)))

    def set_grippers(self, positions: Mapping[str, float]):
        holds = {a: self.get_robot_state().joint_positions[a] for a in positions}
        return self.contracts.ExecutionResult(ok=True, steps_executed=1, status="success",
                                              final_observation=self.step(self._joint_action(holds, dict(positions))).observation)

    def close_gripper(self, *, arm: str = "primary"):
        return self.set_gripper(0.0, arm=arm)

    def go_home(self, *, arm: str = "primary"):
        return self._move_joints({arm: HOME_Q})

    def _move_joints(self, targets: Mapping[str, np.ndarray], max_ticks: int = 200):
        c = self.contracts
        steps, result = 0, None
        for _ in range(max_ticks):
            result = self.step(self._joint_action(targets))
            steps += 1
            if all(np.max(np.abs(result.observation.robot_state.joint_positions[a] - np.asarray(q))) < 0.03
                   for a, q in targets.items()) or result.truncated:
                break
        ok = bool(result and result.ok and not result.truncated)
        return c.ExecutionResult(ok=ok, steps_executed=steps, status="success" if ok else "timeout",
                                 final_observation=result.observation if result else None)

    # ---- success (host only; never injected)
    def check_success(self) -> bool:
        return bool(self.twin is not None and self.twin.task_success())

    # ---- extensions (injected as so101.*)
    def get_task_metadata(self) -> Mapping[str, object]:
        m = self.metadata
        return {"suite": m.suite_name, "task_id": m.task_id, "task_name": m.task_name, "language": m.language,
                "family": m.family, "objects": [{"name": o.name, "kind": o.kind, "color": o.color,
                                                 "size_m": o.size_m, "height_m": o.height_m,
                                                 "graspable": o.graspable} for o in m.objects],
                "arms": dict(self.arm_aliases), "task_arm": "primary", "base_frame": BASE_FRAME,
                "cameras": list(self.twin.camera_names), "depth": None}

    def get_controller_metadata(self) -> Mapping[str, object]:
        lo, hi = self.action_bounds
        return {"embodiment": EMBODIMENT, "arm_names": list(self.arm_aliases), "arms": dict(self.arm_aliases),
                "joint_names": list(ARM_JOINTS), "dof_per_arm": 5,
                "action_lower_bounds": lo.tolist(), "action_upper_bounds": hi.tolist(),
                "action_semantics": "absolute joint positions (rad), 5 per arm; gripper 0 closed .. 1 open",
                "control_frequency_hz": self.control_frequency, "control_period_s": self.control_period_s,
                "base_frame": BASE_FRAME, "cameras": list(self.twin.camera_names), "depth": None,
                "pose_convention": ("5-DoF: tool x = approach (fingers), tool z = jaw opening axis. Reachable "
                                    "orientations: approach in the arm's vertical plane or straight down, any roll. "
                                    "Build them with so101.grasp_pose(position, yaw_deg, pitch_deg)."),
                "ik_solver": os.environ.get("CAP_HARNESS_SO101_IK", IK_SOLVER), "grasp_backend": GRASP_BACKEND,
                "ik_solvers": {"so101": "5-DoF pose only (fast)",
                               "pyroki": "5-DoF pose + collision costs: table, camera mount, other arm, and the "
                                         "straight joint path from the start (needs pyroki installed)"},
                "look_posture": "so101.look() moves arms out of the overhead camera's view"}

    def grasp_pose(self, position, yaw_deg: float = 0.0, pitch_deg: float = 90.0, z_offset_m: float = 0.0,
                   arm: str = "primary"):
        """A Pose the 5-DoF arm can reach: tool point at ``position`` (+ z_offset_m), approach pitched
        ``pitch_deg`` below horizontal (90 = straight down), jaws opening along world yaw ``yaw_deg``."""
        p = np.asarray(position, float).reshape(3) + [0.0, 0.0, float(z_offset_m)]
        pose5 = Pose5D(tuple(p), float(pitch_deg), float(yaw_deg))
        rot = matrix_from_pose5d(pose5, self.twin.kinematics[self._arm(arm)].pan_axis_xy())
        return self.contracts.Pose(p, _quat(rot), BASE_FRAME)

    def look(self, arm: str | None = None):
        """Swing arm(s) out of the overhead camera's view (both by default); then localize."""
        aliases = (arm,) if arm else [a for a, side in self.arm_aliases.items() if side in self.twin.look_arms]
        targets = {a: LOOK_Q[self._arm(a)] for a in aliases}
        return self._move_joints(targets, max_ticks=120)

    # ---- hooks read by the patched CapApi / IK provider
    def ik_request(self, target_pose, state, arm):
        if target_pose.frame != BASE_FRAME:
            raise ValueError(f"SO-101 poses are in frame {BASE_FRAME!r}, got {target_pose.frame!r}")
        return target_pose, state

    def project_mask_rgb(self, segmentation, camera_name: str, target_frame: str):
        """Depth-free mask -> PointCloud: carve the object's column from the mask and the table plane.

        The height comes from the task object whose name or colour matches the segmentation label;
        if none matches, 3 cm is assumed and reported."""
        c = self.contracts
        if target_frame != BASE_FRAME:
            raise ValueError(f"SO-101 point clouds are in frame {BASE_FRAME!r}")
        mask = np.asarray(segmentation.mask, bool)
        camera = self.twin.camera(camera_name)
        if mask.mean() > 0.5:
            # A scene request (generate_grasps asks for the whole image): without depth, the honest scene
            # is the table plane as this camera sees it.
            vs, us = np.nonzero(mask[::8, ::8])
            points = camera.pixels_to_plane(np.column_stack([us * 8, vs * 8]), 0.0)
            points = points[np.isfinite(points).all(axis=1)]
            return c.PointCloud(points=points, frame=BASE_FRAME)
        label = (segmentation.label or "").lower()
        info = next((o for o in self.metadata.objects if o.name in label), None) or \
            next((o for o in self.metadata.objects if o.color in label), None)
        height = info.height_m if info else 0.03
        loc = localize([(camera, mask)], height_m=height, expected_size_m=info.size_m if info else None,
                       square=not info or info.kind == "cube")
        if not loc.ok:
            raise ValueError(f"no depth camera; RGB carving could not place the mask: {loc.reason}")
        return c.PointCloud(points=loc.points, frame=BASE_FRAME)


# ---------------------------------------------------------------------------------------------------- providers
# Each provider only translates between ASPIRE's contracts and a harness-neutral toolkit piece
# (so101_adapter.tools): the solving, segmenting and grasp planning live there, shared with every other harness.
def _ik_result(adapter, arm: str, res, pose5) -> object:
    c, ApiError, ErrorCode = adapter.contracts, adapter.ApiError, adapter.ErrorCode
    diagnostics = {"position_error_m": res.position_error_m, "pitch_error_deg": res.pitch_error_deg,
                   "yaw_error_deg": res.yaw_error_deg, "pose5d": pose5.as_dict(),
                   **{k: v for k, v in res.diagnostics.items() if k != "limits_rad"}}
    if not res.ok:
        return c.IKResult(ok=False, arm=arm, embodiment=EMBODIMENT, diagnostics=diagnostics,
                          error=ApiError(ErrorCode.IK_UNREACHABLE, res.reason,
                                         details={"closest_joint_positions": res.q.tolist()}))
    return c.IKResult(ok=True, joint_positions=res.q, arm=arm, embodiment=EMBODIMENT, diagnostics=diagnostics)


class So101IKProvider:
    """IKProvider over a toolkit IKSolver (default: 5-DoF DLS). A framed Pose whose orientation needs a 6th joint
    is refused with the reason."""

    def __init__(self, adapter: So101AspireAdapter, solver=None):
        self.adapter = adapter
        self.solver = solver or DlsIK()

    def solve_ik(self, target_pose, robot_state, *, arm: str = "primary"):
        c, ApiError, ErrorCode = self.adapter.contracts, self.adapter.ApiError, self.adapter.ErrorCode
        robot, twin_arm = self.adapter.robot, self.adapter._arm(arm)
        pose5, why = to_pose5d(robot, twin_arm, target_pose.position, _rot(target_pose.quaternion_wxyz))
        if pose5 is None:
            return c.IKResult(ok=False, arm=arm, embodiment=EMBODIMENT, error=ApiError(ErrorCode.IK_UNREACHABLE, why))
        # Exact orientation: ASPIRE verifies the final quaternion, so a 180-deg-flipped wrist would fail it.
        res = self.solver.solve(robot, twin_arm, pose5, q_init=robot_state.joint_positions[arm], exact_yaw=True)
        return _ik_result(self.adapter, arm, res, pose5)


class So101PyrokiIKProvider(So101IKProvider):
    """IKProvider ``pyroki``: the toolkit's PyrokiIK (5-DoF with collision costs: table, overhead-camera mount,
    the other arm, and the straight joint path ASPIRE then executes from the start joints). A solution whose path
    would hit something is refused with the reason (add a waypoint, e.g. lift first)."""

    def __init__(self, adapter: So101AspireAdapter, *, require_clear_path: bool = True):
        super().__init__(adapter, solver=None)
        self.require_clear_path = require_clear_path
        self._pyroki = None
        self._lock = threading.Lock()
        self.extra_obstacles: tuple = ()

    def prepare(self) -> None:
        """Build the solver (and compile it, PyrokiIK warms up) on a background thread now, so the first IK call
        does not pay for it. Used when pyroki is the run's IK; otherwise it is built on first use."""
        threading.Thread(target=lambda: self.solver, daemon=True, name="pyroki-build").start()

    @property
    def solver(self):
        with self._lock:
            if self._pyroki is None:
                self._pyroki = PyrokiIK(self.adapter.twin.model, require_clear_path=self.require_clear_path)
        self._pyroki.extra_obstacles = self.extra_obstacles
        return self._pyroki

    @solver.setter
    def solver(self, _value):
        pass

    @property
    def pair(self):
        return self.solver.pair


class So101GraspProvider:
    """GraspProvider over a toolkit GraspPlanner (default: top-down, which needs no depth). Candidates are for the
    primary arm; each becomes a framed Pose the IK providers accept."""

    def __init__(self, adapter: So101AspireAdapter, planner=None):
        self.adapter = adapter
        self.planner = planner or TopDownGrasper()

    def generate_grasps(self, point_cloud, *, scene_point_cloud=None, geometry=None, max_candidates=None):
        c, ApiError, ErrorCode = self.adapter.contracts, self.adapter.ApiError, self.adapter.ErrorCode
        pts = np.asarray(point_cloud.points, float)
        if len(pts) < 4:
            return c.GraspSet(ok=False, error=ApiError(ErrorCode.NO_GRASP, "empty point cloud (object not localized)"))
        primary = self.adapter.arm_aliases["primary"]
        scene = None if scene_point_cloud is None else np.asarray(scene_point_cloud.points, float)
        grasps = self.planner.plan(self.adapter.robot, pts, scene_points=scene, arms=(primary,))
        ok = [g for g in grasps if g.arm]
        if not ok:
            why = "; ".join(sorted({g.why_not for g in grasps if g.why_not}))
            return c.GraspSet(ok=False, error=ApiError(
                ErrorCode.NO_GRASP, f"no grasp the primary arm can reach ({self.planner.name}): " + (why or
                "object too wide for the jaws, or outside the 5-DoF reach with the fingers pointing down")))
        q_now = self.adapter.robot.joints(primary)
        candidates = []
        for g in ok[: max_candidates or len(ok)]:
            pose = self.adapter.grasp_pose(g.position, yaw_deg=g.yaw_deg, pitch_deg=g.pitch_deg)
            candidates.append(c.GraspCandidate(pose=pose, score=float(g.score), width_m=float(g.width_m),
                                               approach_distance_m=PREGRASP_M,
                                               metadata={"strategy": self.planner.name, "jaw_yaw_deg": g.yaw_deg,
                                                         "pitch_deg": g.pitch_deg, "wrist_roll_now_rad": float(q_now[4])}))
        return c.GraspSet(ok=True, grasps=tuple(candidates))


So101TopDownGraspProvider = So101GraspProvider       # earlier name


class So101SegmentationProvider:
    """SegmentationProvider over a toolkit Segmenter (colour by default; SAM3 / auto via SO101_SEGMENTER)."""

    def __init__(self, segmenter=None, robot_pixels=None):
        """``robot_pixels(camera, (W, H))``: pixels that see the robot itself, dropped from every mask."""
        self.segmenter = segmenter or ColorSegmenter()
        self.robot_pixels = robot_pixels

    def _set(self, observation, found, empty_reason: str):
        from cap_harness.contracts import Segmentation, SegmentationSet
        from cap_harness.errors import ApiError, ErrorCode

        if not found:
            return SegmentationSet(ok=False, error=ApiError(ErrorCode.NO_SEGMENTATION, empty_reason))
        return SegmentationSet(ok=True, segmentations=tuple(
            Segmentation(mask=m.mask, label=m.label, score=float(m.score), camera_name=observation.frame,
                         frame=observation.frame, box_xyxy=np.asarray(m.box_xyxy, float)) for m in found))

    def segment_text(self, observation, query: str):
        from cap_harness.contracts import SegmentationSet
        from cap_harness.errors import ApiError, ErrorCode

        try:
            rgb = np.asarray(observation.rgb)
            found = self.segmenter.segment(rgb, query)
            if found and self.robot_pixels is not None:
                found = without_robot(found, self.robot_pixels(observation.frame, (rgb.shape[1], rgb.shape[0])))
        except (ValueError, ConnectionError) as exc:
            return SegmentationSet(ok=False, error=ApiError(ErrorCode.NO_SEGMENTATION, str(exc)))
        return self._set(observation, found, f"no {query!r} in view ({self.segmenter.name} segmenter)")

    def segment_points(self, observation, points_px, *, point_labels=None):
        pts = np.asarray(points_px, float).reshape(-1, 2)
        found = [m for u, v in pts for m in self.segmenter.segment_point(np.asarray(observation.rgb), u, v)]
        return self._set(observation, found, "no object at the points")


So101ColorSegmentationProvider = So101SegmentationProvider       # earlier name


def _setting(name: str, default: str) -> str:
    """SO101_<NAME>, falling back to the earlier CAP_HARNESS_SO101_<NAME>."""
    return os.environ.get(f"SO101_{name}") or os.environ.get(f"CAP_HARNESS_SO101_{name}") or default


def build_cap_api(adapter: So101AspireAdapter, *, recorder=None, trace=None):
    """The CapApi for an SO-101 run. ``trace(provider, name)`` wraps providers (TracedProvider in run.py).
    Backends come from the toolkit settings: SO101_SEGMENTER (color | sam3 | auto), SO101_GRASPER (top-down |
    contact-graspnet), SO101_IK (so101 | pyroki)."""
    from cap_harness.api import CapApi
    from cap_harness.contracts import MotionStrategy

    trace = trace or (lambda provider, _name: provider)
    segmenter = make_segmenter(_setting("SEGMENTATION", "") or _setting("SEGMENTER", "color"))
    segmentation = trace(So101SegmentationProvider(
        segmenter, robot_pixels=lambda camera, size: adapter.robot.robot_pixels(camera, size)), f"so101-{segmenter.name}")
    ik_providers = {IK_SOLVER: trace(So101IKProvider(adapter), IK_SOLVER)}
    default_ik = _setting("IK", IK_SOLVER)
    if pyroki_available():   # "pyroki" = collision-aware 5-DoF IK; only when pyroki/JAX are installed here
        pyroki_provider = So101PyrokiIKProvider(adapter)
        if default_ik == "pyroki":
            pyroki_provider.prepare()            # build + compile now, not on the first move
        ik_providers["pyroki"] = trace(pyroki_provider, "pyroki")
    if default_ik not in ik_providers:
        raise RuntimeError(f"SO101_IK={default_ik!r} is not available here; "
                           f"choose from {sorted(ik_providers)} (pyroki needs `pip install pyroki`)")
    grasp_providers = {GRASP_BACKEND: trace(So101GraspProvider(adapter), GRASP_BACKEND)}
    if _setting("GRASPER", "top-down") in ("contact-graspnet", "graspnet"):
        # Contact-GraspNet on the toolkit's planner; it needs a metric cloud (depth), which ASPIRE's
        # mask_to_point_cloud on this rig does not give (it carves), so it is offered, not made the default.
        grasp_providers["so101-contact-graspnet"] = trace(
            So101GraspProvider(adapter, make_grasper("contact-graspnet")), "so101-contact-graspnet")
    return CapApi(
        adapter,
        segmentation_provider=segmentation,
        grasp_providers=grasp_providers,
        ik_providers=ik_providers,
        default_camera="overhead",
        default_motion_strategy=MotionStrategy(ik_solver=default_ik),
        default_grasp_backend=GRASP_BACKEND,
        recorder=recorder,
    )
