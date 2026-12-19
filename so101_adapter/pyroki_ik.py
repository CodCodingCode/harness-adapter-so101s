"""PyRoki IK for the SO-101: the same 5-DoF targets as kinematics.py, plus collision costs.

``kinematics.ArmKinematics`` solves pose only. This solver minimises, in one least-squares problem,

    pose error (position + pitch + jaw yaw, the 5-DoF task)
    + world collision    (table top, the overhead-camera mount, the other arm, optional extra obstacles)
    + self collision     (non-adjacent links of the same arm)
    + joint limits       (the real rig's ranges, as the twin applies them)
    + a small pull toward the current joints (less motion when several solutions exist)

so IK steers around obstacles instead of returning a pose the arm cannot get to without hitting something.

Two stages, because joint-space least squares with collision costs pulling against the pose does not always
converge on its own (measured: it missed 3 of 40 reachable, collision-free targets that the pose-only solver
found):

1. ``ArmKinematics.solve`` (exact, ~0.1 s), then a compiled collision check of its answer (and of the straight
   joint path to it). Most targets end here.
2. Only if that answer is blocked: the PyRoki problem above, seeded with stage 1's answer plus structured and
   random seeds. The best collision-free solution wins; otherwise ok=False with what was in the way.

Measured 2026-12-03 on 40 random targets, each taken from a pose that MuJoCo shows touching nothing, itself
included (left arm, right arm at home, real wrist camera mounts from wrist_mount.py): 32 solved, 0 of them in
contact in MuJoCo; ~0.15 s mean, 0.63 s max. Of the 8 refused, 7 are too close to the mount or the other arm
under the margins below (some only because the spheres add their own padding on top) and 1 was missed by the
search. The spheres are never farther from an obstacle than the true geometry (0 mm worst case); on average
they read ~8 mm closer to the mount and ~15 mm closer to the other arm.

Built from the twin's MuJoCo model, not from a separate URDF: the kinematic chain (body offsets, joint axes,
calibrated limits) and the tool point (the ``<arm>_gripperframe`` site) are read from the model, so FK agrees
with ``ArmKinematics`` exactly (checked by tests). Collision geometry is a set of spheres fitted to the
model's collision geoms (each geom's box tiled with spheres that enclose their cell, so the spheres cover the
geom), with spheres inside larger ones removed.

Spheres within ``fingertip_exempt_m`` of the tool point skip the *world* checks: at a grasp the fingertips
are meant to be at the object and near the table, and grasp selection decides that contact, not IK. They
still count for self collision and for the other arm.

Needs ``pyroki`` (JAX). Import is lazy, so the rest of the adapter works without it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .kinematics import (ANGLE_WEIGHT_M_PER_RAD, ARM_JOINTS, ArmKinematics, IKResult, Pose5D, jaw_yaw_error,
                         pose5d_from_matrix)

SPHERE_CELL_M = 0.03            # target tile size when covering a collision box with spheres
WORLD_MARGIN_M = 0.010          # keep links this far from the table / mount / extra obstacles
OTHER_ARM_MARGIN_M = 0.015      # and this far from the other arm (the real-rig bridge checks >= 15 mm)
SELF_MARGIN_M = 0.004
FINGERTIP_EXEMPT_M = 0.045
RANDOM_SEEDS = 4               # random restarts for stage 2 (after the structured seeds)
STATIC_WORLD_GEOMS = ("mount_post_collision", "mount_head_collision")   # the table is a half-space at z=0


# ------------------------------------------------------------------------------------------- model -> URDF
def _rpy(rot: np.ndarray) -> tuple[float, float, float]:
    pitch = math.atan2(-rot[2, 0], math.hypot(rot[0, 0], rot[1, 0]))
    if abs(abs(pitch) - math.pi / 2) < 1e-7:
        return math.atan2(-rot[0, 1], rot[1, 1]), pitch, 0.0
    return math.atan2(rot[2, 1], rot[2, 2]), pitch, math.atan2(rot[1, 0], rot[0, 0])


def _quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def _origin(pos, rot) -> str:
    return (f'<origin xyz="{pos[0]:.9f} {pos[1]:.9f} {pos[2]:.9f}" '
            f'rpy="{" ".join(f"{a:.12f}" for a in _rpy(rot))}"/>')


def arm_chain(model: mujoco.MjModel, arm: str) -> list[int]:
    """Body ids from the arm's first body under the world down to the body that carries the tool site."""
    body = int(model.site_bodyid[model.site(f"{arm}_gripperframe").id])
    chain = []
    while body != 0:
        chain.append(body)
        body = int(model.body_parentid[body])
    return chain[::-1]


def arm_urdf(model: mujoco.MjModel, arm: str, tool_offset=(0.0, 0.0, 0.0)) -> str:
    """A URDF for one arm, rooted at the world frame, with a fixed ``tool`` link at the gripper site."""
    joint_names = {f"{arm}_{j}" for j in ARM_JOINTS}
    parts = ['<?xml version="1.0"?>', f'<robot name="so101_{arm}">', '<link name="world"/>']
    parent = "world"
    for body in arm_chain(model, arm):
        name = model.body(body).name
        parts.append(f'<link name="{name}"/>')
        joints = [j for j in range(model.njnt) if model.jnt_bodyid[j] == body]
        hinge = [j for j in joints if model.joint(j).name in joint_names]
        if len(joints) > 1 or (joints and not hinge):
            raise ValueError(f"unexpected joints on {name}: {[model.joint(j).name for j in joints]}")
        origin = _origin(model.body_pos[body], _quat_mat(model.body_quat[body]))
        if hinge:
            j = hinge[0]
            if np.linalg.norm(model.jnt_pos[j]) > 1e-9 or abs(model.qpos0[model.jnt_qposadr[j]]) > 1e-9:
                raise ValueError(f"{model.joint(j).name}: offset joint anchors / ref are not supported")
            ax, (lo, hi) = model.jnt_axis[j], model.jnt_range[j]
            parts.append(f'<joint name="{model.joint(j).name}" type="revolute"><parent link="{parent}"/>'
                         f'<child link="{name}"/>{origin}<axis xyz="{ax[0]} {ax[1]} {ax[2]}"/>'
                         f'<limit lower="{lo:.9f}" upper="{hi:.9f}" effort="10" velocity="10"/></joint>')
        else:
            parts.append(f'<joint name="{name}_fixed" type="fixed"><parent link="{parent}"/>'
                         f'<child link="{name}"/>{origin}</joint>')
        parent = name
    site = model.site(f"{arm}_gripperframe").id
    srot = _quat_mat(model.site_quat[site])
    spos = model.site_pos[site] + srot @ np.asarray(tool_offset, float)
    parts.append(f'<link name="{arm}_tool"/>')
    parts.append(f'<joint name="{arm}_tool_fixed" type="fixed"><parent link="{parent}"/>'
                 f'<child link="{arm}_tool"/>{_origin(spos, srot)}</joint>')
    parts.append("</robot>")
    return "\n".join(parts)


# ------------------------------------------------------------------------------------------- spheres
def _tile_box(center, half, rot, pos, cell: float) -> list[tuple[np.ndarray, float]]:
    """Cover a box (centre/half-extents in its own frame, placed by rot/pos) with enclosing spheres."""
    half = np.maximum(np.asarray(half, float), 1e-4)
    n = np.maximum(1, np.ceil(2 * half / cell)).astype(int)
    size = 2 * half / n
    radius = 0.5 * float(np.linalg.norm(size))
    out = []
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                local = np.asarray(center) - half + size * (np.array([i, j, k]) + 0.5)
                out.append((pos + rot @ local, radius))
    return out


def _prune(spheres: list[tuple[np.ndarray, float]]) -> list[tuple[np.ndarray, float]]:
    """Drop spheres that lie entirely inside another one (largest first)."""
    kept: list[tuple[np.ndarray, float]] = []
    for c, r in sorted(spheres, key=lambda s: -s[1]):
        if not any(np.linalg.norm(c - kc) + r <= kr + 1e-9 for kc, kr in kept):
            kept.append((c, r))
    return kept


def arm_spheres(model: mujoco.MjModel, arm: str, cell: float = SPHERE_CELL_M) -> dict[str, dict[str, list]]:
    """{link name: {"centers": [...], "radii": [...]}} in each link's frame, covering every collision geom
    of the arm. Geoms on bodies below the tool body (moving jaw, wrist camera mount) go to that body, at both
    ends of the gripper's range, so the jaw is covered open or closed.

    Each geom is tiled on its own: the gripper's many small mesh pieces each get a tight sphere, which keeps
    the folded home pose clear (merging them into one coarse tiling made it look self-colliding: the true
    gripper-to-shoulder gap at home is 22 mm). ~140 spheres per arm with the real wrist camera mount; JAX evaluates the pairs in one batch."""
    chain = arm_chain(model, arm)
    in_chain = set(chain)
    data = mujoco.MjData(model)
    grip = model.joint(f"{arm}_gripper")
    per_link: dict[int, list] = {b: [] for b in chain}
    for angle in model.jnt_range[grip.id]:
        data.qpos[:] = model.qpos0
        data.qpos[grip.qposadr[0]] = angle
        mujoco.mj_kinematics(model, data)
        for g in range(model.ngeom):
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            body = int(model.geom_bodyid[g])
            link = body
            while link and link not in in_chain:
                link = int(model.body_parentid[link])
            if not link:
                continue
            moves_with_gripper = body not in in_chain
            if not moves_with_gripper and angle != model.jnt_range[grip.id][0]:
                continue                                    # rigid on its link: add once
            lrot, lpos = data.xmat[link].reshape(3, 3), data.xpos[link]
            grot, gpos = data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
            rot, pos = lrot.T @ grot, lrot.T @ (gpos - lpos)          # geom frame in link frame
            aabb = model.geom_aabb[g]
            per_link[link] += _tile_box(aabb[:3], aabb[3:], rot, pos, cell)
    out = {}
    for b, spheres in per_link.items():
        spheres = _prune(spheres)
        if spheres:
            out[model.body(b).name] = {"centers": [c.tolist() for c, _ in spheres], "radii": [r for _, r in spheres]}
    return out


# ------------------------------------------------------------------------------------------- solver
@dataclass(frozen=True)
class CollisionReport:
    clearance_m: float                     # min signed distance minus margin over all active checks (<0 = too close)
    worst: str                             # what that was against
    by_kind: dict


class So101PyrokiArm:
    """PyRoki model of one SO-101 arm (kinematics + collision spheres) built from the twin's model."""

    def __init__(self, model: mujoco.MjModel, arm: str, *, tool_offset=(0.0, 0.0, 0.0),
                 sphere_cell_m: float = SPHERE_CELL_M, fingertip_exempt_m: float = FINGERTIP_EXEMPT_M):
        import io

        import jax.numpy as jnp
        import pyroki as pk
        import yourdfpy

        self.model, self.arm = model, arm
        self.urdf_xml = arm_urdf(model, arm, tool_offset)
        urdf = yourdfpy.URDF.load(io.StringIO(self.urdf_xml), load_meshes=False, build_scene_graph=True)
        self.robot = pk.Robot.from_urdf(urdf)
        names = tuple(self.robot.joints.actuated_names)
        expected = tuple(f"{arm}_{j}" for j in ARM_JOINTS)
        if names != expected:
            raise RuntimeError(f"actuated joint order {names} != {expected}")
        self.tool_index = self.robot.links.names.index(f"{arm}_tool")
        self.spheres = arm_spheres(model, arm, sphere_cell_m)
        self.coll = pk.collision.RobotCollision.from_sphere_decomposition(self.spheres, urdf)
        self.limits = np.stack([np.asarray(self.robot.joints.lower_limits), np.asarray(self.robot.joints.upper_limits)], 1)
        # Per-sphere world-check mask: fingertip spheres (near the tool point) are exempt.
        link_of = np.asarray(self.coll._geom_to_link_idx)
        fk_home = np.asarray(self.robot.forward_kinematics(jnp.zeros(5)))
        tool = fk_home[self.tool_index]
        centers = self._sphere_centers_local()
        world = np.array([_se3_apply(fk_home[l], c) for l, c in zip(link_of, centers)])
        self.world_mask = (np.linalg.norm(world - _se3_apply(tool, np.zeros(3)), axis=1) > fingertip_exempt_m).astype(float)
        self.num_spheres = len(link_of)
        self.kin = ArmKinematics(model, arm, tool_offset=tool_offset)   # stage 1: exact pose-only solve
        self._jit = None
        self._clear_jit = None

    def _sphere_centers_local(self) -> np.ndarray:
        return np.asarray(self.coll.coll.pose.translation())

    # -------------------------------------------------------------- FK / geometry
    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        import jaxlie

        T = np.asarray(self.robot.forward_kinematics(np.asarray(q, float)))[self.tool_index]
        return T[4:].copy(), np.asarray(jaxlie.SO3(T[:4]).as_matrix())

    def spheres_world(self, q) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) centres and (N,) radii of this arm's collision spheres at q, in the world frame."""
        coll = self.coll.at_config(self.robot, np.asarray(q, float))
        return np.asarray(coll.pose.translation()), np.asarray(coll.radius)

    # -------------------------------------------------------------- world
    def world(self, *, other_arm_spheres=None, extra=(), table=True, static=True) -> dict:
        """Obstacles as a dict of PyRoki geometries: ``table`` (half-space z=0), ``static`` (camera mount boxes),
        ``other_arm`` (spheres, from ``spheres_world`` of the other arm), ``extra`` (any CollGeom, e.g. a
        Heightmap built from depth; each entry is checked separately)."""
        import jax.numpy as jnp
        import pyroki as pk

        out = {}
        if table:
            out["table"] = pk.collision.HalfSpace.from_point_and_normal(jnp.zeros(3), jnp.array([0.0, 0.0, 1.0]))
        if static:
            boxes = [g for g in STATIC_WORLD_GEOMS if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) >= 0]
            if boxes:
                ids = [self.model.geom(g).id for g in boxes]
                out["mount"] = pk.collision.Box.from_extent(
                    jnp.asarray(2 * self.model.geom_size[ids]), jnp.asarray(self.model.geom_pos[ids]),
                    jnp.asarray(self.model.geom_quat[ids]))
        if other_arm_spheres is not None:
            centers, radii = other_arm_spheres
            out["other_arm"] = pk.collision.Sphere.from_center_and_radius(jnp.asarray(centers), jnp.asarray(radii))
        for i, geom in enumerate(extra):
            out[f"extra{i}"] = geom
        return out

    @staticmethod
    def _margin(kind: str) -> float:
        return OTHER_ARM_MARGIN_M if kind == "other_arm" else WORLD_MARGIN_M

    def _clearances(self, qs: np.ndarray, world: dict) -> dict[str, np.ndarray]:
        """Clearance (signed distance minus margin) per obstacle kind for a batch of configs (B, 5), compiled."""
        import jax
        import jax.numpy as jnp
        import jax_dataclasses as jdc

        if getattr(self, "_clear_jit", None) is None:
            robot, coll = self.robot, self.coll
            world_mask = jnp.asarray(self.world_mask)
            has_self = bool(len(coll.active_idx_i))

            @jdc.jit
            def clear(qs, world):
                def one(q):
                    out = {}
                    for kind, geom in world.items():
                        d = coll.compute_world_collision_distance(robot, q, geom)
                        if kind != "other_arm":
                            d = jnp.where(world_mask[:, None] > 0, d, jnp.inf)
                        out[kind] = d.min() - (OTHER_ARM_MARGIN_M if kind == "other_arm" else WORLD_MARGIN_M)
                    if has_self:
                        out["self"] = coll.compute_self_collision_distance(robot, q).min() - SELF_MARGIN_M
                    return out
                return jax.vmap(one)(qs)

            self._clear_jit = clear
        return {k: np.asarray(v) for k, v in self._clear_jit(jnp.asarray(np.atleast_2d(qs), dtype=jnp.float32), world).items()}

    @staticmethod
    def _report(by_kind: dict[str, float]) -> CollisionReport:
        worst = min(by_kind, key=by_kind.get) if by_kind else ""
        return CollisionReport(by_kind.get(worst, math.inf), worst, by_kind)

    def collision_report(self, q, world: dict) -> CollisionReport:
        """Signed clearance (distance minus margin) of q against each obstacle kind and the arm itself."""
        return self._report({k: float(v[0]) for k, v in self._clearances(np.asarray(q, float)[None], world).items()})

    def path_report(self, q0, q1, world: dict, steps: int = 24) -> CollisionReport:
        """Worst clearance along the straight joint-space path q0 -> q1 (what ``interpolation`` executes)."""
        t = np.linspace(0.0, 1.0, steps)[:, None]
        qs = np.asarray(q0, float) + (np.asarray(q1, float) - np.asarray(q0, float)) * t
        return self._report({k: float(v.min()) for k, v in self._clearances(qs, world).items()})

    # -------------------------------------------------------------- IK
    def _build(self):
        import jax
        import jax.numpy as jnp
        import jax_dataclasses as jdc
        import jaxlie
        import jaxls
        import pyroki as pk
        from pyroki.collision._collision import colldist_from_sdf

        robot, coll, tool = self.robot, self.coll, self.tool_index

        @jaxls.Cost.factory
        def pose5_cost(vals, joint_var, target, pitch, yaw, yaw_on, symmetric, weight):
            T = robot.forward_kinematics(vals[joint_var])[tool]
            rot = jaxlie.SO3(T[:4]).as_matrix()
            approach, jaw = rot[:, 0], rot[:, 2]
            r_pos = target - T[4:]
            r_pitch = ANGLE_WEIGHT_M_PER_RAD * (pitch - jnp.arcsin(jnp.clip(-approach[2], -1.0, 1.0)))
            want = jnp.array([jnp.cos(yaw), jnp.sin(yaw), 0.0])
            want = want - jnp.dot(want, approach) * approach
            want = want / jnp.maximum(jnp.linalg.norm(want), 1e-6)
            ang = jnp.arctan2(jnp.dot(jnp.cross(jaw, want), approach), jnp.dot(jaw, want))
            ang = jnp.where(symmetric > 0, ang - jnp.pi * jnp.round(ang / jnp.pi), ang)
            r_yaw = ANGLE_WEIGHT_M_PER_RAD * ang * yaw_on
            return weight * jnp.concatenate([r_pos, jnp.stack([r_pitch, r_yaw])])

        @jaxls.Cost.factory
        def masked_world_cost(vals, joint_var, geom, mask, margin, weight):
            d = coll.compute_world_collision_distance(robot, vals[joint_var], geom)
            return (-colldist_from_sdf(d, margin) * mask[:, None] * weight).flatten()

        @jdc.jit
        def solve(seed, rest, target, pitch, yaw, yaw_on, symmetric, world: dict, masks: dict, margins: dict):
            var = robot.joint_var_cls(0)
            costs = [
                pose5_cost(var, target, pitch, yaw, yaw_on, symmetric, 100.0),
                pk.costs.limit_cost(robot, var, 100.0),
                pk.costs.rest_cost(var, rest, 0.02),
            ]
            if len(coll.active_idx_i):
                costs.append(pk.costs.self_collision_cost(robot, coll, var, SELF_MARGIN_M, 20.0))
            for kind, geom in world.items():
                costs.append(masked_world_cost(var, geom, masks[kind], margins[kind], 20.0))
            sol = (jaxls.LeastSquaresProblem(costs=costs, variables=[var]).analyze()
                   .solve(verbose=False, linear_solver="dense_cholesky",
                          trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
                          initial_vals=jaxls.VarValues.make([var.with_value(seed)])))
            return sol[var]

        self._jit = solve
        _ = jax  # keep import for side effects (platform init) explicit

    def _seeds(self, target: Pose5D, q_init) -> list[np.ndarray]:
        lo, hi = self.limits.T
        seeds = [] if q_init is None else [np.clip(np.asarray(q_init, float), lo, hi)]
        # Pan toward the target: measured, as in ArmKinematics (pan axis sign depends on the mounting).
        q0 = np.clip(np.array([0.0, -0.8, 0.8, 1.57, 0.0]), lo, hi)
        anchor = self.fk(np.r_[0.0, q0[1:]])[0][:2]
        pan_origin = np.asarray(self.robot.forward_kinematics(q0))[self.robot.links.names.index(f"{self.arm}_shoulder")][4:6]
        b0 = math.atan2(*(anchor - pan_origin)[::-1])
        q_test = q0.copy(); q_test[0] = 0.1
        b1 = math.atan2(*(self.fk(q_test)[0][:2] - pan_origin)[::-1])
        sign = 1.0 if (b1 - b0 + math.pi) % (2 * math.pi) - math.pi > 0 else -1.0
        bearing = math.atan2(*(np.asarray(target.position[:2]) - pan_origin)[::-1])
        pan = float(np.clip(sign * ((bearing - b0 + math.pi) % (2 * math.pi) - math.pi), lo[0], hi[0]))
        for lift, elbow, flex in ((-0.8, 0.8, 1.57), (-0.2, 0.2, 1.4), (-1.2, 1.4, 1.2), (0.3, -0.3, 1.5)):
            seeds.append(np.clip(np.array([pan, lift, elbow, flex, 0.0]), lo, hi))
        key = np.round(np.r_[target.position, target.pitch_deg, target.yaw_deg or 0.0] * 1000).astype(np.int64)
        rng = np.random.default_rng([int(abs(k)) % (2**32) for k in key])
        seeds += [rng.uniform(lo, hi) for _ in range(RANDOM_SEEDS)]
        return seeds

    def _solve_inputs(self, target: Pose5D, q_init, world: dict, symmetric_jaw: bool):
        """(rest, target args, masks, margins) for the compiled stage-2 solve, built the same way for a real solve
        and for warmup() (same shapes and dtypes, so warmup's compile is the one solve reuses)."""
        import jax.numpy as jnp

        masks = {k: jnp.asarray(self.world_mask if k != "other_arm" else np.ones(self.num_spheres)) for k in world}
        margins = {k: self._margin(k) for k in world}
        rest = np.asarray(q_init if q_init is not None else np.zeros(5), float)
        yaw = math.radians(target.yaw_deg) if target.yaw_deg is not None else 0.0
        args = (jnp.asarray(target.position), math.radians(target.pitch_deg), yaw,
                0.0 if target.yaw_deg is None else 1.0, 1.0 if symmetric_jaw else 0.0)
        return rest, args, masks, margins

    def warmup(self, world: dict | None = None, q=None) -> None:
        """Compile now what the first solve would otherwise compile (JAX traces on first call, seconds): the
        clearance check for one pose and for a straight path, and the stage-2 solver, for this world's shape (its
        obstacle kinds and sphere counts; a world of another shape, e.g. with extra obstacles, compiles again)."""
        import jax.numpy as jnp

        if self._jit is None:
            self._build()
        world = self.world() if world is None else world
        lo, hi = self.limits.T
        q = np.clip(np.zeros(5) if q is None else np.asarray(q, float), lo, hi)
        self.collision_report(q, world)
        self.path_report(q, q, world)
        pos, rot = self.fk(q)
        target = pose5d_from_matrix(pos, rot)
        rest, args, masks, margins = self._solve_inputs(target, q, world, True)
        np.asarray(self._jit(jnp.asarray(q), jnp.asarray(rest), *args, world, masks, margins))

    def solve(self, target: Pose5D, q_init=None, *, world: dict | None = None, symmetric_jaw: bool = True,
              position_tolerance_m: float = 0.004, angle_tolerance_deg: float = 4.0,
              require_clear_path: bool = False) -> IKResult:
        """Solve a Pose5D with collision costs. Never raises for unreachable or blocked targets: returns
        ok=False with the best q and the reason. ``diagnostics`` carries the clearance report (and the
        straight-path report from q_init when given)."""
        import jax.numpy as jnp

        if self._jit is None:
            self._build()
        world = self.world() if world is None else world
        rest, args, masks, margins = self._solve_inputs(target, q_init, world, symmetric_jaw)
        lo, hi = self.limits.T
        candidates = []

        def consider(q, solver):
            pos_err, pitch_err, yaw_err = self._errors(q, target, symmetric_jaw)
            pose_ok = pos_err <= position_tolerance_m and pitch_err <= angle_tolerance_deg and yaw_err <= angle_tolerance_deg
            report = self.collision_report(q, world)
            path = self.path_report(q_init, q, world) if q_init is not None else None
            clear = report.clearance_m >= 0.0 and (not require_clear_path or path is None or path.clearance_m >= 0.0)
            travel = float(np.abs(q - rest).sum())
            path_clear = path is None or path.clearance_m >= 0.0
            # Rank: pose ok and collision-free first, then a clear straight path, then least travel.
            candidates.append(((not pose_ok, not clear, not path_clear, travel if pose_ok and clear else pos_err),
                               q, pos_err, pitch_err, yaw_err, report, path, solver))
            return pose_ok and clear and path_clear

        # Stage 1: the exact pose-only solver (fast, converges reliably), then check it for collisions.
        first = self.kin.solve(target, q_init, symmetric_jaw=symmetric_jaw,
                               position_tolerance_m=position_tolerance_m, angle_tolerance_deg=angle_tolerance_deg)
        if not consider(np.clip(first.q, lo, hi), "dls, collision-checked"):
            # Stage 2: blocked or unreachable. Re-solve with collision costs, seeded with stage 1's answer
            # (it holds the pose; the costs push it clear) and with the structured / random seeds.
            seeds = [first.q] + self._seeds(target, q_init)
            for seed in seeds:
                q = np.clip(np.asarray(self._jit(jnp.asarray(seed), jnp.asarray(rest), *args, world, masks, margins)), lo, hi)
                if consider(q, "pyroki, collision costs"):
                    break
        candidates.sort(key=lambda c: c[0])
        _, q, pos_err, pitch_err, yaw_err, report, path, solver = candidates[0]
        pose_ok = pos_err <= position_tolerance_m and pitch_err <= angle_tolerance_deg and yaw_err <= angle_tolerance_deg
        clear = report.clearance_m >= 0.0 and (not require_clear_path or path is None or path.clearance_m >= 0.0)
        reason = ""
        if not pose_ok:
            parts = []
            if pos_err > position_tolerance_m:
                parts.append(f"position off by {pos_err * 1000:.1f} mm")
            if pitch_err > angle_tolerance_deg:
                parts.append(f"pitch off by {pitch_err:.1f} deg")
            if yaw_err > angle_tolerance_deg:
                parts.append(f"jaw yaw off by {yaw_err:.1f} deg")
            reason = "unreachable for the 5-DoF arm within joint limits without collision: " + ", ".join(parts)
        elif not clear:
            what = report if report.clearance_m < 0 else path
            reason = (f"every solution found is too close to {what.worst} "
                      f"({-what.clearance_m * 1000:.1f} mm inside the margin"
                      f"{' along the straight path' if what is path else ''})")
        pos, rot = self.fk(q)
        diagnostics = {"solver": solver, "clearance_m": report.clearance_m, "closest": report.worst,
                       "clearance_by_obstacle_m": report.by_kind, "limits_rad": self.limits.tolist()}
        if path is not None:
            diagnostics.update(path_clearance_m=path.clearance_m, path_closest=path.worst)
        return IKResult(pose_ok and clear, q.copy(), pos_err, pitch_err, yaw_err, pose5d_from_matrix(pos, rot),
                        reason, 0, diagnostics)

    def _errors(self, q, target: Pose5D, symmetric: bool) -> tuple[float, float, float]:
        pos, rot = self.fk(q)
        achieved = pose5d_from_matrix(pos, rot)
        yaw_err = 0.0
        if target.yaw_deg is not None:
            e = jaw_yaw_error(rot[:, 2], rot[:, 0], math.radians(target.yaw_deg), symmetric)
            yaw_err = 0.0 if math.isnan(e) else abs(math.degrees(e))
        return (float(np.linalg.norm(np.asarray(target.position) - pos)),
                abs(target.pitch_deg - achieved.pitch_deg), yaw_err)


def _se3_apply(wxyz_xyz: np.ndarray, p: np.ndarray) -> np.ndarray:
    return _quat_mat(wxyz_xyz[:4]) @ np.asarray(p, float) + wxyz_xyz[4:]


class So101PyrokiPair:
    """Both arms, so each arm's IK can treat the other arm (at its current joints) as an obstacle."""

    def __init__(self, model: mujoco.MjModel, arms=("left", "right"), **kwargs):
        self.arms = {arm: So101PyrokiArm(model, arm, **kwargs) for arm in arms}

    def world_for(self, arm: str, joints: dict, *, extra=()) -> dict:
        others = [a for a in self.arms if a != arm and a in joints]
        spheres = None
        if others:
            parts = [self.arms[o].spheres_world(joints[o]) for o in others]
            spheres = (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
        return self.arms[arm].world(other_arm_spheres=spheres, extra=extra)

    def warmup(self, joints: dict | None = None, *, extra=()) -> None:
        """Compile every arm's solver for the world the pair builds (the other arm as spheres): see
        So101PyrokiArm.warmup. ``joints``: any joints of the right shape (zeros by default)."""
        joints = joints or {a: np.zeros(5) for a in self.arms}
        for arm, a in self.arms.items():
            a.warmup(self.world_for(arm, joints, extra=extra), joints.get(arm))

    def solve(self, arm: str, target: Pose5D, joints: dict, *, extra=(), **kwargs) -> IKResult:
        return self.arms[arm].solve(target, joints.get(arm), world=self.world_for(arm, joints, extra=extra), **kwargs)
