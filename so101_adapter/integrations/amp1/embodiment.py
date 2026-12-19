"""The two-arm SO-101 as AMP declares a robot: an EmbodimentSpec and a RobotDescription with link meshes.

Both are read from the calibrated twin's MuJoCo model (the same model the station's geometry comes from), so a
recalibration of the twin reaches AMP too. Frames:

- **AMP robot root** = the rig's midpoint between the two arm bases, on the table top: +x forward (the arms reach
  along the twin's +y), +y to the robot's left (the twin's -x, where the left arm stands), +z up.
  ``T_ROOT_WORLD`` maps twin world coordinates into it.
- **TCP** = the twin's ``<arm>_gripperframe`` site (the gripper profile's tool point). Its x axis points out of the
  jaws (approach) and its z axis is the jaw closing axis.

The SO-101 arm has 5 joints: AMP's IK solves full 6D poses by damped least squares and reports the leftover
orientation error, so a pose whose approach direction is not in the arm's vertical plane is reachable only
approximately. ``ROBOT_NOTES`` tells the model so.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from . import ensure_amp

ensure_amp()

from amp.contracts.embodiment import (  # noqa: E402
    ActionSegment,
    ArmSpec,
    CameraSpec,
    DriveSpec,
    EmbodimentSpec,
    EndEffectorSpec,
    GripperSpec,
    JointSpec,
    Kinematics,
    LinkSpec,
    RobotDescription,
    WorkspaceSpec,
)
from amp.link.robot import description_sha256  # noqa: E402

NAME = "so101_dual"
ROOT = "so101_root"
SIDES = ("left", "right")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
BASE_Y_WORLD = -0.22                       # both arm bases stand at twin y = -0.22, x = +-0.116
T_ROOT_WORLD = np.array([[0.0, 1.0, 0.0, -BASE_Y_WORLD],
                         [-1.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0],
                         [0.0, 0.0, 0.0, 1.0]])
T_WORLD_ROOT = np.linalg.inv(T_ROOT_WORLD)
CAMERAS = {"overhead": ("root", "scene"),
           "left_wrist": ("left_camera_mount", "wrist"),
           "right_wrist": ("right_camera_mount", "wrist")}
CONTROL_DT = 0.04                          # 25 Hz: divides the twin's 500 Hz physics
QD_MAX = 2.0                               # rad/s, the twin's joint rate limit (So101Twin.joint_rate_limit)
# Fin-Ray jaws (measured in the twin at the tool point, across the closing axis): ~5 cm apart at 0.6 rad, ~8 cm
# usable near full open. The jaw pivots, so the opening is not linear in the command; AMP's "linear" model is
# the closest it has.
MAX_WIDTH_M = 0.08
CLOSED_EMPTY, HELD_BELOW = 0.99, 0.95      # wire reading (0 open .. 1 closed): the twin reads 0.9999 closed on air
TIP_REACH_M = (0.01, 0.01)
WORKSPACE_BOX = (-0.12, 0.62, -0.55, 0.55, -0.02, 0.45)     # root frame: x, y, z (min, max) pairs
TABLE_REGION = (0.0, 0.62, 0.5, -0.05, 0.10, -0.02, 0.05)  # x_lo, x_hi, |y| max, z_lo, z_hi, clamp lo, hi
VISUAL_GROUPS = (2,)                       # the arm's visual meshes (collision hulls are group 3)
EXTRA_MESH_BODIES = ("camera_mount",)      # the real wrist-camera bracket and module (geom group 5 in the twin)

ROBOT_NOTES = """\
**This robot: two SO-101 arms (5 joints each) with Fin-Ray grippers.**
- Each arm has 5 joints: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll. It cannot hold an
  arbitrary orientation. Reachable gripper orientations: the approach direction (TCP x axis, out of the jaws)
  must lie in the vertical plane through the arm's base and the TCP; within it any tilt from straight down to
  horizontal; wrist_roll then turns the jaws about the approach axis. Straight down (`top_down(pos, yaw_deg)`)
  is reachable at any yaw. An `ik()` answer always reports `rot_err_deg`: read it; a few degrees is normal for a
  pose built by hand, tens of degrees means that orientation is not reachable from this arm's base.
- The robot root is midway between the two arm bases, on the table top (z = 0). The left arm's base is at
  y = +0.116, the right arm's at y = -0.116. The arms reach about 0.40 m from their base.
- The grippers are Fin-Ray jaws: one fixed jaw and one jaw that swings open about a pivot, with soft blades that
  wrap around what they grip. They open about 5 cm at half command and about 8 cm fully open. The right
  gripper is a mirror build: its moving jaw is on the other side.
- Cameras: `overhead` (fixed, looking down at the table from behind the arms) and one wrist camera per arm,
  mounted on the outer side of the gripper.
- The arms can touch each other: plan the two arms so they do not cross paths near the middle of the table.
"""


def _mat(pos, quat) -> np.ndarray:
    T = np.eye(4)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    T[:3, :3] = R.reshape(3, 3)
    T[:3, 3] = pos
    return T


def _flat(T: np.ndarray) -> tuple[float, ...]:
    return tuple(float(x) for x in np.asarray(T, float).reshape(-1))


def _box_mesh(half) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = half
    v = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def _geom_mesh(model, g) -> tuple[np.ndarray, np.ndarray] | None:
    """Geom g's (verts, faces) in its own frame, or None for a type we do not mesh."""
    t = model.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = model.geom_dataid[g]
        va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
        return model.mesh_vert[va:va + vn].astype(float), model.mesh_face[fa:fa + fn].astype(np.int64)
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return _box_mesh(model.geom_size[g])
    return None


def _link_meshes(model, body: int, include_all: bool) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(mesh name, verts in the body frame, faces) of a body's visual geoms (all meshed geoms if include_all)."""
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body:
            continue
        if not include_all and model.geom_group[g] not in VISUAL_GROUPS:
            continue
        if include_all and model.geom_group[g] not in (*VISUAL_GROUPS, 5):
            continue
        vf = _geom_mesh(model, g)
        if vf is None:
            continue
        v, f = vf
        T = _mat(model.geom_pos[g], model.geom_quat[g])
        v = v @ T[:3, :3].T + T[:3, 3]
        name = model.geom(g).name or f"{model.body(body).name}_geom{g}"
        out.append((name, v, f))
    return out


def _arm_bodies(model, side: str) -> list[int]:
    """The arm's bodies below <side>_base, parents before children."""
    base = model.body(f"{side}_base").id
    out, todo = [], [base]
    while todo:
        b = todo.pop(0)
        out.append(b)
        todo.extend(c for c in range(model.nbody) if c != b and model.body_parentid[c] == b)
    return out


def robot_description(model, data) -> tuple[RobotDescription, dict]:
    """Both arms of the twin under the AMP robot root, with their visual meshes (metres, link frames).

    ``data`` must have been through mj_forward (the bases' world poses are read from it)."""
    links, joints, meshes = [LinkSpec(ROOT)], [], {}
    for side in SIDES:
        bodies = _arm_bodies(model, side)
        for b in bodies:
            name = model.body(b).name
            include_all = any(name.endswith(s) for s in EXTRA_MESH_BODIES)
            named = []
            for mesh, v, f in _link_meshes(model, b, include_all):
                meshes[mesh] = (v.astype("<f4"), f.astype("<u4"))
                named.append(mesh)
            links.append(LinkSpec(name, tuple(named)))
            if b == bodies[0]:
                T_world_base = _mat(data.xpos[b], data.xquat[b])
                joints.append(JointSpec(name=f"{side}_base_mount", type="fixed", parent=ROOT, child=name,
                                        origin=_flat(T_ROOT_WORLD @ T_world_base)))
                continue
            parent = model.body(model.body_parentid[b]).name
            origin = _flat(_mat(model.body_pos[b], model.body_quat[b]))
            jn = model.body_jntnum[b]
            if jn == 0:
                joints.append(JointSpec(name=f"{name}_fixed", type="fixed", parent=parent, child=name,
                                        origin=origin))
                continue
            if jn != 1:
                raise ValueError(f"body {name}: {jn} joints, AMP needs one per link")
            j = model.body_jntadr[b]
            if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or np.linalg.norm(model.jnt_pos[j]) > 1e-9:
                raise ValueError(f"joint {model.joint(j).name}: AMP needs a hinge at its body's origin")
            joints.append(JointSpec(name=model.joint(j).name, type="revolute", parent=parent, child=name,
                                    origin=origin, axis=tuple(float(x) for x in model.jnt_axis[j]),
                                    limits=tuple(float(x) for x in model.jnt_range[j])))
    return RobotDescription(root=ROOT, links=tuple(links), joints=tuple(joints)), meshes


def tcp_in_gripper(model, side: str) -> np.ndarray:
    """T_ee_tcp: the gripperframe site in the <side>_gripper body frame."""
    s = model.site(f"{side}_gripperframe").id
    if model.body(model.site_bodyid[s]).name != f"{side}_gripper":
        raise ValueError(f"{side}_gripperframe is not on {side}_gripper")
    return _mat(model.site_pos[s], model.site_quat[s])


def gripper_range(model, side: str) -> tuple[float, float]:
    """(closed, open) angle of the gripper joint, rad (= its actuator's ctrl range)."""
    lo, hi = model.actuator_ctrlrange[model.actuator(f"{side}_gripper").id]
    return float(lo), float(hi)


def embodiment(model, description: RobotDescription, meshes: dict, *, q_home: dict | None = None,
               control_dt: float = CONTROL_DT, camera_size: dict | None = None) -> EmbodimentSpec:
    """so101_dual naming the description's sha. ``q_home``: {arm: 5 joint angles} (default: the twin's home)."""
    from so101_adapter.twin import HOME_Q

    sha = description_sha256(description, meshes)
    arms, hands = [], []
    for side in SIDES:
        names = tuple(f"{side}_{j}" for j in ARM_JOINTS)
        ids = [model.joint(n).id for n in names]
        rng = model.jnt_range[ids]
        home = np.asarray((q_home or {}).get(side, HOME_Q), float)
        arms.append(ArmSpec(name=side, joints=names, q_min=tuple(rng[:, 0]), q_max=tuple(rng[:, 1]),
                            qd_max=(QD_MAX,) * 5, q_home=tuple(np.clip(home, rng[:, 0], rng[:, 1])),
                            base_link=f"{side}_base", flange_link=f"{side}_gripper",
                            kinematics=Kinematics("chain", sha)))
        closed, opened = gripper_range(model, side)
        grip = GripperSpec(kind="parallel_jaw", model="linear", stroke_m=MAX_WIDTH_M, max_width_m=MAX_WIDTH_M,
                           closed_empty=CLOSED_EMPTY, held_below=HELD_BELOW,
                           finger_joints=(f"{side}_gripper",), finger_open=(opened,), finger_closed=(closed,),
                           tip_reach_m=TIP_REACH_M)
        hands.append(EndEffectorSpec(name=f"{side}_hand", arm=side, ee_link=f"{side}_gripper",
                                     T_flange_ee=_flat(np.eye(4)), T_ee_tcp=_flat(tcp_in_gripper(model, side)),
                                     gripper=grip, closing_axis="z", approach_axis="x"))
    size = camera_size or {}
    cameras = tuple(CameraSpec(name, *size.get(name, (640, 480)), mount=mount, depth=False, role=role)
                    for name, (mount, role) in CAMERAS.items())
    return EmbodimentSpec(
        name=NAME, arms=tuple(arms), end_effectors=tuple(hands), cameras=cameras,
        action=(ActionSegment("joint_pos_abs", "left", 5), ActionSegment("gripper01", "left_hand", 1),
                ActionSegment("joint_pos_abs", "right", 5), ActionSegment("gripper01", "right_hand", 1)),
        control_dt=control_dt,
        drive=DriveSpec(tau_s=0.12, tau_band_s=(0.06, 0.25)),
        workspace=WorkspaceSpec(support="table", box=WORKSPACE_BOX, table_region=TABLE_REGION),
    )


def world_to_root(T_world) -> np.ndarray:
    return T_ROOT_WORLD @ np.asarray(T_world, float)


def quat_wxyz(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


def gripper01(opening: float) -> float:
    """Twin opening (0 closed .. 1 open) -> AMP wire reading (0 open .. 1 closed)."""
    return float(min(1.0, max(0.0, 1.0 - opening)))


def deg(x) -> float:
    return math.degrees(float(x))
