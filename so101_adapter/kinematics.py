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


STALL_ITERS, STALL_GAIN = 10, 1e-7     # _dls stops when 10 iterations improve the residual < 0.1 um


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def jaw_yaw_error(jaw_axis: np.ndarray, approach: np.ndarray, yaw: float, symmetric: bool = True) -> float:
    """Signed angle (rad, about the approach axis) from the current jaw axis to the requested yaw.

    The requested direction is world yaw ``yaw`` projected onto the plane normal to the approach.
    Returns NaN when that projection degenerates (horizontal approach pointing along the yaw).
    """
    # Plain-float maths (this runs ~800 times per IK solve; numpy's per-call overhead on 3-vectors dominated it).
    ax, ay, az = float(approach[0]), float(approach[1]), float(approach[2])
    jx, jy, jz = float(jaw_axis[0]), float(jaw_axis[1]), float(jaw_axis[2])
    wx, wy = math.cos(yaw), math.sin(yaw)
    d = wx * ax + wy * ay
    wx, wy, wz = wx - d * ax, wy - d * ay, -d * az
    norm = math.sqrt(wx * wx + wy * wy + wz * wz)
    if norm < 1e-6:
        return float("nan")
    wx, wy, wz = wx / norm, wy / norm, wz / norm
    cross_dot = (jy * wz - jz * wy) * ax + (jz * wx - jx * wz) * ay + (jx * wy - jy * wx) * az
    angle = math.atan2(cross_dot, jx * wx + jy * wy + jz * wz)
    if symmetric and abs(angle) > math.pi / 2:
        angle -= math.copysign(math.pi, angle)
    return angle


def _yaw_error_from_dots(ydot: np.ndarray, symmetric: bool) -> np.ndarray:
    """jaw_yaw_error for frames given as ydot (..., 3) = the requested yaw direction Y = (cos, sin, 0) dotted with
    the tool frame's columns (approach a, y, jaw j). For an orthonormal frame the projected direction
    w = (Y - (Y.a) a) / |.| gives (j x w).a = -Y.y / |.| and j.w = Y.j / |.|, so the angle is atan2(-Y.y, Y.j)
    (the same numbers to rounding); NaN where |.| = sqrt(1 - (Y.a)^2) < 1e-6."""
    angle = np.arctan2(-ydot[..., 1], ydot[..., 2])
    if symmetric:
        angle = np.where(np.abs(angle) > math.pi / 2, angle - np.copysign(math.pi, angle), angle)
    return np.where(1.0 - ydot[..., 0] * ydot[..., 0] < 1e-12, np.nan, angle)


_YZX, _ZXY = np.array([1, 2, 0]), np.array([2, 0, 1])


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a x b over the last axis (np.cross's own overhead dominated on these small arrays)."""
    return a[..., _YZX] * b[..., _ZXY] - a[..., _ZXY] * b[..., _YZX]


def _xml_floats(values) -> str:
    return " ".join(repr(float(v)) for v in values)


class _ChainBatch:
    """K copies of one arm's kinematic chain (root transform, bodies, 5 hinges, tool site) in a private MjModel,
    so ONE mj_kinematics call does forward kinematics for K joint vectors (IK seeds run in lockstep)."""

    def __init__(self, xml: str, k: int):
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.k = k

    def fk(self, q: np.ndarray):
        """q (n, 5) angles minus qpos0 -> site positions (n, 3), rotations (n, 3, 3), joint axes and anchors
        (n, 5, 3), all world frame. Views into the private MjData: valid until the next call."""
        n, d = len(q), self.data
        d.qpos[:5 * n] = q.reshape(-1)
        mujoco.mj_kinematics(self.model, d)
        # Copy c's joints are 5c..5c+4 (each copy's bodies are nested in chain order).
        return (d.site_xpos[:n], d.site_xmat[:n].reshape(n, 3, 3),
                d.xaxis[:5 * n].reshape(n, 5, 3), d.xanchor[:5 * n].reshape(n, 5, 3))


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
        self.dof_ids = model.jnt_dofadr[self.joint_ids]
        self.site_body = int(model.site_bodyid[self.site_id])
        self._jacp, self._jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self._home = np.array([0.0, -0.8, 0.8, 1.57, -0.0487])
        self._symmetric = True
        self._chain_path: tuple[list[int], int] | None = None  # (world -> site body, index of the first arm joint's body)
        self._batch: tuple[np.ndarray, _ChainBatch] | None = None  # (chain constants it was built from, private model)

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
        tx, ty, tz = target.position
        pitch = math.asin(min(1.0, max(-1.0, float(-approach[2]))))
        rows = [tx - pos[0], ty - pos[1], tz - pos[2],
                ANGLE_WEIGHT_M_PER_RAD * (math.radians(target.pitch_deg) - pitch)]
        if target.yaw_deg is not None:
            err = jaw_yaw_error(jaw, approach, math.radians(target.yaw_deg), self._symmetric)
            rows.append(ANGLE_WEIGHT_M_PER_RAD * (0.0 if math.isnan(err) else err))
        return np.array(rows, dtype=float)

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
        chain = self._chain_batch(len(seeds))
        if chain is not None:   # all seeds in lockstep; same choice as the sequential loop below
            qs, iters, costs = self._dls_batch(chain, seeds, target, lo, hi, max_iters, stop_below=5e-4)
            seeds = []
            for q, it, cost in zip(qs, iters, costs):
                if best is None or cost < best[0] - 1e-9:
                    best = (float(cost), q, int(it))
                if cost < 5e-4:
                    break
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
        norms = []
        for i in range(max_iters):
            r = self._residual(q, target)
            if np.linalg.norm(r[:3]) < 3e-4 and np.all(np.abs(r[3:]) < ANGLE_WEIGHT_M_PER_RAD * math.radians(0.3)):
                return q, i
            # Stalled (an unreachable target, or pinned at a joint limit): no gain in STALL_ITERS iterations.
            norms.append(float(np.linalg.norm(r)))
            if i >= STALL_ITERS and norms[-1 - STALL_ITERS] - norms[-1] < STALL_GAIN:
                return q, i
            jac = self._jacobian(q, target, r, eps)
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(r.size), r)
            q = np.clip(q + np.clip(step, -0.2, 0.2), lo, hi)
        return q, max_iters

    # ------------------------------------------------------------------ batched IK (all seeds at once)
    def _chain_batch(self, k: int) -> _ChainBatch | None:
        """A private model holding >= k copies of this arm's chain, rebuilt if the source chain changed; None when
        the chain has joints other than the 5 arm hinges (then IK falls back to the per-seed loop)."""
        m = self.model
        if self._chain_path is None:                 # the body tree of a compiled model never changes
            path, b = [], self.site_body
            while b > 0:
                path.append(b)
                b = int(m.body_parentid[b])
            path.reverse()
            jointed = [b for b in path if m.body_jntnum[b]]
            ok = (jointed and all(m.body_jntnum[b] == 1 for b in jointed)
                  and [int(m.body_jntadr[b]) for b in jointed] == [int(j) for j in self.joint_ids]
                  and all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in self.joint_ids))
            self._chain_path = (path, path.index(jointed[0]) if ok else -1)
        path, first = self._chain_path
        if first < 0:
            return None
        # Everything mj_kinematics reads for this chain; rebuild if any of it changed in the source model.
        sig = np.concatenate([m.body_pos[path].ravel(), m.body_quat[path].ravel(), m.jnt_pos[self.joint_ids].ravel(),
                              m.jnt_axis[self.joint_ids].ravel(), m.site_pos[self.site_id], m.site_quat[self.site_id]])
        if self._batch is not None and self._batch[1].k >= k and np.array_equal(self._batch[0], sig):
            return self._batch[1]
        self._set(self._home)                        # bodies above the first arm joint do not move with q
        root = path[first - 1] if first else 0
        xml = f'<body pos="{_xml_floats(self._data.xpos[root])}" quat="{_xml_floats(self._data.xquat[root])}">'
        for b in path[first:]:
            xml += (f'<body pos="{_xml_floats(m.body_pos[b])}" quat="{_xml_floats(m.body_quat[b])}">'
                    '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>')
            if m.body_jntnum[b]:
                j = int(m.body_jntadr[b])
                xml += f'<joint type="hinge" pos="{_xml_floats(m.jnt_pos[j])}" axis="{_xml_floats(m.jnt_axis[j])}"/>'
        xml += (f'<site pos="{_xml_floats(m.site_pos[self.site_id])}" quat="{_xml_floats(m.site_quat[self.site_id])}"/>'
                + "</body>" * (len(path) - first + 1))
        k = max(k, 1 + 4 + 8)                        # q_init + structured seeds + default restarts: build once
        self._batch = (sig, _ChainBatch("<mujoco><worldbody>" + xml * k + "</worldbody></mujoco>", k))
        return self._batch[1]

    def _dls_batch(self, chain: _ChainBatch, seeds, target: Pose5D, lo, hi, max_iters: int,
                   stop_below: float | None = None):
        """_dls from every seed at once (same maths, same exits, per seed). Returns (q (n, 5), iterations (n,),
        final residual norms (n,)). With ``stop_below``, stops as soon as a seed with a norm below it has
        finished and every seed before it has too (what solve()'s sequential loop needs); unfinished seeds
        then have NaN norms."""
        n = len(seeds)
        q = np.array(seeds, dtype=float)
        q0 = self.model.qpos0[self.qpos_ids]
        q0 = q0 if q0.any() else None
        offset = self.tool_offset if self.tool_offset.any() else None
        rows = 5 if target.yaw_deg is not None else 4
        tpos = np.asarray(target.position, dtype=float)
        tpitch = math.radians(target.pitch_deg)
        yaw = None if target.yaw_deg is None else math.radians(target.yaw_deg)
        cy, sy = (0.0, 0.0) if yaw is None else (math.cos(yaw), math.sin(yaw))
        sym, wgt = self._symmetric, ANGLE_WEIGHT_M_PER_RAD
        ang_tol = wgt * math.radians(0.3)
        damp = 1e-3 * np.eye(rows)
        active = np.ones(n, dtype=bool)
        iters = np.full(n, max_iters)
        costs = np.full(n, np.nan)
        norms = np.empty((max_iters + 1, n))
        r = np.empty((n, rows))
        jac = np.empty((n, rows, 5))
        vx = np.zeros((n, 3, 3 if yaw is not None else 1))
        for i in range(max_iters + 1):
            pos, rot, axes, anchors = chain.fk(q if q0 is None else q - q0)
            if offset is not None:
                pos = pos + rot @ offset
            a = rot[:, :, 0]
            r[:, :3] = tpos - pos
            r[:, 3] = wgt * (tpitch - np.arcsin(np.minimum(1.0, np.maximum(-1.0, -a[:, 2]))))
            if yaw is not None:
                ydot = cy * rot[:, 0, :] + sy * rot[:, 1, :]      # Y . (approach, y, jaw)
                e0 = _yaw_error_from_dots(ydot, sym)
                r[:, 4] = wgt * np.where(np.isnan(e0), 0.0, e0)
            norms[i] = nrm = np.sqrt(np.einsum("ij,ij->i", r, r))
            done = (np.einsum("ij,ij->i", r[:, :3], r[:, :3]) < 9e-8) & (np.abs(r[:, 3:]) < ang_tol).all(axis=1)
            if i >= STALL_ITERS:
                done |= norms[i - STALL_ITERS] - nrm < STALL_GAIN
            if i == max_iters:
                done[:] = True
            done &= active
            if done.any():
                costs[done], iters[done] = nrm[done], i
                active &= ~done
                if not active.any():
                    break
                if stop_below is not None:
                    first_open = int(np.argmax(active))
                    if (costs[:first_open] < stop_below).any():
                        break
            # -d(residual)/dq = d f/dq. Turning about joint k's world axis w_k changes u.v by w_k.(v x u) for frame
            # column v and fixed u, so one matmul gives every angle row: pitch = asin(-a.z), yaw = atan2(-Y.y, Y.jaw).
            jac[:, :3] = _cross(axes, pos[:, None, :] - anchors).transpose(0, 2, 1)
            cos_pitch = np.sqrt(np.maximum(1e-12, 1.0 - a[:, 2] * a[:, 2]))
            vx[:, 0, 0], vx[:, 1, 0] = rot[:, 1, 0], -rot[:, 0, 0]           # a x z
            if yaw is not None:                                             # y x Y, jaw x Y
                vx[:, 0, 1:], vx[:, 1, 1:] = -sy * rot[:, 2, 1:], cy * rot[:, 2, 1:]
                vx[:, 2, 1:] = sy * rot[:, 0, 1:] - cy * rot[:, 1, 1:]
            dots = axes @ vx                                                # (n, 5 joints, 3)
            jac[:, 3] = (-wgt * dots[:, :, 0]) / cos_pitch[:, None]
            if yaw is not None:
                de = (ydot[:, 1, None] * dots[:, :, 2] - ydot[:, 2, None] * dots[:, :, 1]) / (1.0 - ydot[:, 0, None] ** 2)
                jac[:, 4] = np.where(np.isnan(e0)[:, None], 0.0, -wgt * de)
            jt = jac.transpose(0, 2, 1)
            step = (jt @ np.linalg.solve(jac @ jt + damp, r[:, :, None]))[:, :, 0]
            step = np.where(active[:, None], np.minimum(0.2, np.maximum(-0.2, step)), 0.0)
            q = np.minimum(hi, np.maximum(lo, q + step))   # finished seeds: +0 and already within limits
        return q, iters, costs

    def _jacobian(self, q, target, r, eps):
        """-d(residual)/dq from ONE kinematics pass (mj_jac at the tool point), instead of 5 more FK calls: position
        rows exactly; the pitch row in closed form; the yaw row by turning the approach and jaw axes about each
        joint's rotation axis by eps (no FK)."""
        pos, rot = self.fk(q)                                    # also leaves _data at q
        mujoco.mj_comPos(self.model, self._data)
        mujoco.mj_jac(self.model, self._data, self._jacp, self._jacr, pos, self.site_body)
        jp, jr = self._jacp[:, self.dof_ids], self._jacr[:, self.dof_ids]
        # _dls's convention (as the finite differences it replaces): jac = -d(residual)/dq = d f(q)/dq.
        jac = np.empty((r.size, 5))
        jac[:3] = jp
        wx, wy, wz = jr                                          # each (5,): joint k's rotation axis * rate
        ax, ay, az = float(rot[0, 0]), float(rot[1, 0]), float(rot[2, 0])      # approach
        cos_pitch = math.sqrt(max(1e-12, 1.0 - az * az))
        jac[3] = ANGLE_WEIGHT_M_PER_RAD * (-(wx * ay - wy * ax) / cos_pitch)   # d pitch: -(w x a)_z / cos
        if r.size > 4:
            yaw = math.radians(target.yaw_deg)
            jx, jy, jz = float(rot[0, 2]), float(rot[1, 2]), float(rot[2, 2])  # jaw
            e0 = jaw_yaw_error((jx, jy, jz), (ax, ay, az), yaw, self._symmetric)
            for k in range(5):                                   # turn both axes about joint k's axis by eps
                u, v, w = float(wx[k]) * eps, float(wy[k]) * eps, float(wz[k]) * eps
                a1 = (ax + v * az - w * ay, ay + w * ax - u * az, az + u * ay - v * ax)
                j1 = (jx + v * jz - w * jy, jy + w * jx - u * jz, jz + u * jy - v * jx)
                e1 = jaw_yaw_error(j1, a1, yaw, self._symmetric)
                de = 0.0 if (math.isnan(e0) or math.isnan(e1)) else (e1 - e0) / eps
                jac[4, k] = -ANGLE_WEIGHT_M_PER_RAD * de
        return jac

    def _prefer_roll_near(self, q, target, q_init, lo, hi):
        """Jaws are symmetric (yaw and yaw+180 both grasp), but the tool point is off the roll axis, so the
        flipped wrist is a different solution: re-converge from it, keep it only if it is as good, and
        return whichever is nearer q_init's wrist roll (less wrist travel)."""
        if q_init is None:
            return q
        base_cost = float(np.linalg.norm(self._residual(q, target)))
        options = [q]
        seeds = []
        for delta in (math.pi, -math.pi):
            seed = q.copy(); seed[4] += delta
            if lo[4] <= seed[4] <= hi[4]:
                seeds.append(seed)
        chain = self._chain_batch(len(seeds)) if seeds else None
        if chain is not None:
            alts, _, costs = self._dls_batch(chain, seeds, target, lo, hi, 80)
            options += [alt for alt, cost in zip(alts, costs) if cost <= max(base_cost * 1.5, 5e-4)]
            seeds = []
        for seed in seeds:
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
