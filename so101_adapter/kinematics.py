"""5-DoF kinematics for one SO-101 arm (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll).

A 5-DoF arm cannot reach an arbitrary 6-DoF pose, so targets here are 5-DoF by construction:

    Pose5D(position, pitch_deg=90, yaw_deg=None)

- ``position``: world metres of the tool point (the ``<arm>_gripperframe`` site, between the fingertips).
- ``pitch_deg``: angle of the approach (finger) axis below horizontal. 90 = straight down (the default,
  reachable everywhere the arm reaches), 0 = horizontal. The approach always lies in the arm's own
  vertical plane, which is what the pan joint already points at the target; that is the DoF the arm lacks.
- ``yaw_deg``: world yaw of the jaw opening axis (the direction the fingers open and close along),
  or ``None`` to leave the wrist roll free. Jaw axes are symmetric (yaw and yaw+180 grasp the same way),
  so the solver accepts either. For a top-down grasp of a cube with yaw ``t``, use ``t`` or ``t + 90``.

Tool frame (measured on the twin): site x = approach axis, site z = jaw opening axis, y = z x x.

The solver is damped least squares on a numerical Jacobian of a 5-row task
(position 3, pitch 1, jaw yaw 1; 4 rows when yaw is free), so it is exact for the real link offsets
and never needs a 6-DoF orientation. It respects joint limits (the twin applies the real rig's ranges)
and reports, never hides, a residual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ANGLE_WEIGHT_M_PER_RAD = 0.05  # 1 degree of pitch/yaw error weighs like ~0.9 mm of position error


@dataclass(frozen=True)
class Pose5D:
    position: tuple[float, float, float]
    pitch_deg: float = 90.0
    yaw_deg: float | None = None

    def __post_init__(self) -> None:
        p = np.asarray(self.position, dtype=float).reshape(-1)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("position must be three finite numbers (metres)")
        if not np.isfinite(self.pitch_deg) or not -90.0 <= self.pitch_deg <= 90.0:
            raise ValueError("pitch_deg must be in [-90, 90] (90 = straight down)")
        if self.yaw_deg is not None and not np.isfinite(self.yaw_deg):
            raise ValueError("yaw_deg must be finite or None")
        object.__setattr__(self, "position", tuple(float(v) for v in p))

    def as_dict(self) -> dict:
        return {"position": list(self.position), "pitch_deg": self.pitch_deg, "yaw_deg": self.yaw_deg}


@dataclass(frozen=True)
class IKResult:
    ok: bool
    q: np.ndarray                      # (5,) radians; the best found even when not ok
    position_error_m: float
    pitch_error_deg: float
    yaw_error_deg: float               # 0 when yaw was free
    achieved: Pose5D
    reason: str = ""
    iterations: int = 0
    diagnostics: dict = field(default_factory=dict)


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def jaw_yaw_error(jaw_axis: np.ndarray, approach: np.ndarray, yaw: float, symmetric: bool = True) -> float:
    """Signed angle (rad, about the approach axis) from the current jaw axis to the requested yaw.

    The requested direction is world yaw ``yaw`` projected onto the plane normal to the approach.
    Returns NaN when that projection degenerates (horizontal approach pointing along the yaw).
    """
    want = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    want = want - (want @ approach) * approach
    norm = np.linalg.norm(want)
    if norm < 1e-6:
        return float("nan")
    want /= norm
    angle = math.atan2(float(np.cross(jaw_axis, want) @ approach), float(jaw_axis @ want))
    if symmetric and abs(angle) > math.pi / 2:
        angle -= math.copysign(math.pi, angle)
    return angle


class ArmKinematics:
    """FK/IK for one arm of a MuJoCo model that names joints ``<prefix><joint>``.

    Uses a private MjData, so it never disturbs the simulation it was built from.
    """

    def __init__(self, model: mujoco.MjModel, arm: str, *, site: str | None = None,
                 joint_prefix: str | None = None, tool_offset=(0.0, 0.0, 0.0)):
        """``tool_offset``: the controlled point, in the site frame (x approach, z jaw axis), relative to
        the site. Lets a harness keep its own TCP definition (e.g. 1 cm above the fingertips)."""
        self.model = model
        self.arm = arm
        prefix = f"{arm}_" if joint_prefix is None else joint_prefix
        self.joint_names = tuple(f"{prefix}{j}" for j in ARM_JOINTS)
        self.joint_ids = np.array([model.joint(n).id for n in self.joint_names])
        self.qpos_ids = model.jnt_qposadr[self.joint_ids]
        self.site_id = model.site(site or f"{prefix}gripperframe").id
        self.tool_offset = np.asarray(tool_offset, float).reshape(3)
        self.pan_joint = int(self.joint_ids[0])
        self._data = mujoco.MjData(model)
        self._home = np.array([0.0, -0.8, 0.8, 1.57, -0.0487])
        self._symmetric = True

    # ------------------------------------------------------------------ limits / FK
    @property
    def limits(self) -> np.ndarray:
        """(5, 2) joint limits in radians, read live (the twin narrows them to the real rig)."""
        return self.model.jnt_range[self.joint_ids].copy()

    def _set(self, q: np.ndarray) -> None:
        self._data.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(self.model, self._data)

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Tool position (3,) and rotation matrix (3, 3) for joint angles q (radians)."""
        self._set(np.asarray(q, dtype=float))
        rot = self._data.site_xmat[self.site_id].reshape(3, 3).copy()
        return self._data.site_xpos[self.site_id] + rot @ self.tool_offset, rot

    def fk5(self, q) -> Pose5D:
        pos, rot = self.fk(q)
        return pose5d_from_matrix(pos, rot)

    def pan_axis_xy(self) -> np.ndarray:
        self._set(self._home)
        return self._data.xanchor[self.pan_joint][:2].copy()

    # ------------------------------------------------------------------ IK
    def _residual(self, q: np.ndarray, target: Pose5D) -> np.ndarray:
        pos, rot = self.fk(q)
        approach, jaw = rot[:, 0], rot[:, 2]
        rows = list(np.asarray(target.position) - pos)
        pitch = math.asin(float(np.clip(-approach[2], -1.0, 1.0)))
        rows.append(ANGLE_WEIGHT_M_PER_RAD * (math.radians(target.pitch_deg) - pitch))
        if target.yaw_deg is not None:
            err = jaw_yaw_error(jaw, approach, math.radians(target.yaw_deg), self._symmetric)
            rows.append(ANGLE_WEIGHT_M_PER_RAD * (0.0 if math.isnan(err) else err))
        return np.asarray(rows)

    def _seeds(self, target: Pose5D, q_init: np.ndarray | None) -> list[np.ndarray]:
        lo, hi = self.limits.T
        seeds = [] if q_init is None else [np.clip(np.asarray(q_init, float), lo, hi)]
        # Pan seed: turn the arm's plane toward the target bearing.
        q0 = np.clip(self._home.copy(), lo, hi)
        q0[0] = 0.0
        p0, _ = self.fk(q0)
        anchor = self.pan_axis_xy()
        bearing0 = math.atan2(*(p0[:2] - anchor)[::-1])
        bearing = math.atan2(*(np.asarray(target.position[:2]) - anchor)[::-1])
        # Which way +pan turns the arm in the world, measured rather than read from the body-frame axis.
        q_test = q0.copy(); q_test[0] = 0.1
        p1, _ = self.fk(q_test)
        moved = wrap_pi(math.atan2(*(p1[:2] - anchor)[::-1]) - bearing0)
        axis_sign = 1.0 if moved > 0 else -1.0
        pan = float(np.clip(axis_sign * wrap_pi(bearing - bearing0), lo[0], hi[0]))
        for lift, elbow, flex in ((-0.8, 0.8, 1.57), (-0.2, 0.2, 1.4), (-1.2, 1.4, 1.2), (0.3, -0.3, 1.5)):
            seeds.append(np.clip(np.array([pan, lift, elbow, flex, 0.0]), lo, hi))
        return seeds

    def solve(self, target: Pose5D, q_init=None, *, max_iters: int = 150, random_restarts: int = 8,
              position_tolerance_m: float = 0.004, angle_tolerance_deg: float = 4.0,
              symmetric_jaw: bool = True) -> IKResult:
        """Solve a Pose5D. Never raises for unreachable targets: returns ok=False with the closest q.

        ``symmetric_jaw``: accept the jaw axis flipped 180 deg (same grasp, different wrist roll). Set it
        False when the caller compares full orientations (ASPIRE's move_to_pose check does)."""
        self._symmetric = symmetric_jaw
        lo, hi = self.limits.T
        best = None
        seeds = self._seeds(target, None if q_init is None else np.asarray(q_init, float))
        # Deterministic random restarts after the structured seeds (same target -> same answer).
        key = np.round(np.r_[target.position, target.pitch_deg, target.yaw_deg or 0.0] * 1000).astype(np.int64)
        rng = np.random.default_rng([int(abs(k)) % (2**32) for k in key])
        seeds += [rng.uniform(lo, hi) for _ in range(random_restarts)]
        for seed in seeds:
            q, iters = self._dls(seed, target, lo, hi, max_iters)
            cost = float(np.linalg.norm(self._residual(q, target)))
            if best is None or cost < best[0] - 1e-9:
                best = (cost, q, iters)
            if cost < 5e-4:
                break
        assert best is not None
        q, iters = best[1], best[2]
        if target.yaw_deg is not None and symmetric_jaw:
            q = self._prefer_roll_near(q, target, q_init, lo, hi)
        return self._result(q, target, iters, position_tolerance_m, angle_tolerance_deg)

    def _dls(self, q, target, lo, hi, max_iters):
        q = q.copy()
        eps, damping = 1e-5, 1e-3
        for i in range(max_iters):
            r = self._residual(q, target)
            if np.linalg.norm(r[:3]) < 3e-4 and np.all(np.abs(r[3:]) < ANGLE_WEIGHT_M_PER_RAD * math.radians(0.3)):
                return q, i
            jac = np.empty((r.size, 5))
            for k in range(5):
                dq = np.zeros(5); dq[k] = eps
                jac[:, k] = -(self._residual(q + dq, target) - r) / eps   # residual = target - f(q)
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(r.size), r)
            q = np.clip(q + np.clip(step, -0.2, 0.2), lo, hi)
        return q, max_iters

    def _prefer_roll_near(self, q, target, q_init, lo, hi):
        """Jaws are symmetric (yaw and yaw+180 both grasp), but the tool point is off the roll axis, so the
        flipped wrist is a different solution: re-converge from it, keep it only if it is as good, and
        return whichever is nearer q_init's wrist roll (less wrist travel)."""
        if q_init is None:
            return q
        base_cost = float(np.linalg.norm(self._residual(q, target)))
        options = [q]
        for delta in (math.pi, -math.pi):
            seed = q.copy(); seed[4] += delta
            if not lo[4] <= seed[4] <= hi[4]:
                continue
            alt, _ = self._dls(seed, target, lo, hi, 80)
            if float(np.linalg.norm(self._residual(alt, target))) <= max(base_cost * 1.5, 5e-4):
                options.append(alt)
        return min(options, key=lambda c: abs(c[4] - float(np.asarray(q_init)[4])))

    def _result(self, q, target, iters, pos_tol, ang_tol) -> IKResult:
        pos, rot = self.fk(q)
        achieved = pose5d_from_matrix(pos, rot)
        pos_err = float(np.linalg.norm(np.asarray(target.position) - pos))
        pitch_err = abs(target.pitch_deg - achieved.pitch_deg)
        yaw_err = 0.0
        if target.yaw_deg is not None:
            e = jaw_yaw_error(rot[:, 2], rot[:, 0], math.radians(target.yaw_deg), self._symmetric)
            yaw_err = 0.0 if math.isnan(e) else abs(math.degrees(e))
        ok = pos_err <= pos_tol and pitch_err <= ang_tol and yaw_err <= ang_tol
        reason = ""
        if not ok:
            parts = []
            if pos_err > pos_tol:
                parts.append(f"position off by {pos_err * 1000:.1f} mm")
            if pitch_err > ang_tol:
                parts.append(f"pitch off by {pitch_err:.1f} deg")
            if yaw_err > ang_tol:
                parts.append(f"jaw yaw off by {yaw_err:.1f} deg")
            reason = "unreachable for the 5-DoF arm within joint limits: " + ", ".join(parts)
        return IKResult(ok, q.copy(), pos_err, pitch_err, yaw_err, achieved, reason, iters,
                        {"limits_rad": self.limits.tolist()})


def pose5d_from_matrix(position, rotation) -> Pose5D:
    """The 5-DoF description of a tool pose (pitch of the approach axis, world yaw of the jaw axis)."""
    rot = np.asarray(rotation, dtype=float).reshape(3, 3)
    approach, jaw = rot[:, 0], rot[:, 2]
    pitch = math.degrees(math.asin(float(np.clip(-approach[2], -1.0, 1.0))))
    yaw = math.degrees(math.atan2(jaw[1], jaw[0])) if np.hypot(jaw[0], jaw[1]) > 1e-6 else None
    return Pose5D(tuple(np.asarray(position, float)), pitch, yaw)


def matrix_from_pose5d(pose: Pose5D, pan_axis_xy) -> np.ndarray:
    """A rotation matrix (columns: approach, y, jaw) that a 5-DoF arm can reach for ``pose``.

    The approach lies in the vertical plane through the pan axis and the target. Used to hand
    ASPIRE a Pose whose orientation is reachable, never to command the arm (IK uses Pose5D).
    """
    p = np.asarray(pose.position, float)
    radial = p[:2] - np.asarray(pan_axis_xy, float)
    radial = radial / np.linalg.norm(radial) if np.linalg.norm(radial) > 1e-6 else np.array([0.0, 1.0])
    pitch = math.radians(pose.pitch_deg)
    approach = np.array([math.cos(pitch) * radial[0], math.cos(pitch) * radial[1], -math.sin(pitch)])
    yaw = math.radians(pose.yaw_deg) if pose.yaw_deg is not None else math.atan2(radial[1], radial[0]) + math.pi / 2
    jaw = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    jaw = jaw - (jaw @ approach) * approach
    if np.linalg.norm(jaw) < 1e-6:
        jaw = np.cross(approach, [0.0, 0.0, 1.0])
    jaw /= np.linalg.norm(jaw)
    return np.column_stack([approach, np.cross(jaw, approach), jaw])


def pose5d_from_any(position, rotation, pan_axis_xy, *, tolerance_deg: float = 6.0) -> tuple[Pose5D | None, str]:
    """Convert a 6-DoF request to Pose5D, refusing orientations a 5-DoF arm cannot hold.

    The approach axis must lie (within ``tolerance_deg``) in the vertical plane through the pan axis
    and the target, unless it points (nearly) straight down. Returns (pose, "") or (None, reason).
    """
    pose = pose5d_from_matrix(position, rotation)
    rot = np.asarray(rotation, float).reshape(3, 3)
    approach = rot[:, 0]
    horizontal = np.hypot(approach[0], approach[1])
    if horizontal > math.sin(math.radians(tolerance_deg)):
        radial = np.asarray(position[:2], float) - np.asarray(pan_axis_xy, float)
        if np.linalg.norm(radial) > 1e-6:
            off_plane = abs(math.degrees(wrap_pi(math.atan2(approach[1], approach[0]) - math.atan2(radial[1], radial[0]))))
            off_plane = min(off_plane, 180.0 - off_plane) if pose.pitch_deg < 0 else off_plane
            if off_plane > tolerance_deg:
                return None, (f"orientation needs a 6th joint: the approach axis is {off_plane:.0f} deg out of the "
                              "arm's vertical plane. Use a 5-DoF pose (position, pitch_deg, yaw_deg), e.g. "
                              "so101.grasp_pose(...), or approach straight down (pitch 90).")
    return pose, ""
