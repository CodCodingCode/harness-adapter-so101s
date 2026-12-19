"""Gripper geometry from STL files: load parts, make collision hulls, and measure what the code needs.

Frames. Every SO-101 gripper part is placed on one of two bodies of the stock arm model (robotstudio SO-101, the
frames the twin and the station model share):

* ``fixed``  the gripper body (``gripper``). The stock part printed there is ``wrist_roll_follower_so101_v1``: the
             wrist block WITH the fixed jaw. A custom fixed jaw replaces that whole part.
* ``moving`` the moving-jaw body (``moving_jaw_so101_v1``), on the gripper servo's hinge.

A part's STL is given in its stock mesh's frame by default (``frame: "stock_mesh"``): export it from CAD in the same
coordinates as the stock STL it replaces or attaches to, as most SO-101 gripper remixes are. ``frame: "body"`` takes
the STL in the body frame instead. Either way ``pos`` / ``quat`` (w, x, y, z) move it further.

What ``analyze`` measures, all in the gripper body frame (m), for the unmirrored build:

* ``closed_rad``  the hinge angle where the fingertips first touch, closing from open (unless the profile gives it)
* ``tcp_in_gripper``  the station's tool point: between the closed fingers, ``TCP_SETBACK_M`` back from their ends
* ``twin_tool_point``  the twin's IK point: the stock twin point moved with the fixed finger's inner face (x) and the
  finger ends (z), so every grasp tuned on the stock jaws keeps the same relation to the fingers
* ``gap_spheres``  two measuring points on the fingers' inner faces at the tool point (RigModel.jaw_gap)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

TCP_SETBACK_M = 0.0048          # stock: tool point -99.6 mm vs fingertip end -104.4 mm along the fingers
SPHERE_R = 0.0008
TIP_ZONE_M = 0.035              # fingertip region used to detect closing (keeps the hinge area out of it)
TOUCH_M = 0.0006                # fingers "touch" below this point-cloud distance
SAMPLE_SPACING_M = 0.0005

# Stock mesh poses on their bodies (so101.xml / so101_sim.scene._realistic_gripper)
STOCK_MESH = {
    "fixed": ("wrist_roll_follower_so101_v1", (0.0, -0.000218, 0.00095), (0.0, 1.0, 0.0, 0.0)),
    "moving": ("moving_jaw_so101_v1", (0.0, 0.0, 0.0189), (1.0, 0.0, 0.0, 0.0)),
}
BODY = {"fixed": "gripper", "moving": "moving_jaw_so101_v1"}


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R) -> np.ndarray:
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


@dataclass
class Pose:
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))

    def apply(self, p) -> np.ndarray:
        return np.asarray(p, float).reshape(-1, 3) @ quat_to_mat(self.quat).T + self.pos

    def __mul__(self, other: Pose) -> Pose:      # self then other, i.e. a point in other's frame -> self's parent
        R = quat_to_mat(self.quat)
        return Pose(R @ other.pos + self.pos, mat_to_quat(R @ quat_to_mat(other.quat)))


def stock_mesh_pose(on: str) -> Pose:
    _, pos, quat = STOCK_MESH[on]
    return Pose(np.array(pos, float), np.array(quat, float))


@dataclass
class Part:
    """One STL on the fixed or moving body. ``points`` / ``pieces`` are in the body frame (m)."""
    name: str
    on: str                                   # "fixed" | "moving"
    mesh: Path
    scale: float                              # file units -> m
    pose: Pose                                # file frame -> body frame
    finger: bool = True                       # counts as a finger (closing, tool point, gap)
    collision: str | list = "auto"            # "auto" | "hull" | "none" | [STL pieces, same frame as the mesh]
    hulls: int = 6
    rgba: tuple = (0.15, 0.15, 0.16, 1.0)
    friction: float | None = None
    points: np.ndarray | None = None
    pieces: list = field(default_factory=list)  # convex pieces, body frame, each (n, 3)


def file_scale(units: str | None, extent: float) -> float:
    if units == "m":
        return 1.0
    if units == "mm":
        return 0.001
    return 0.001 if extent > 1.0 else 1.0      # auto: an SO-101 part is never a metre long


def load_mesh(path: Path):
    import trimesh

    m = trimesh.load(str(path), force="mesh")
    if m.is_empty:
        raise ValueError(f"{path}: no triangles")
    return m


def surface_points(mesh, scale: float, spacing: float = SAMPLE_SPACING_M) -> np.ndarray:
    import trimesh

    area = float(mesh.area) * scale * scale
    n = int(min(60000, max(2000, area / (spacing * spacing))))
    pts, _ = trimesh.sample.sample_surface_even(mesh, n, seed=0) if hasattr(trimesh.sample, "sample_surface_even") \
        else trimesh.sample.sample_surface(mesh, n)
    return np.concatenate([np.asarray(mesh.vertices, float), np.asarray(pts, float)]) * scale


def hull(points: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull

    return points[ConvexHull(points).vertices]


def _kmeans(x: np.ndarray, k: int, seed: int = 0, iters: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cent = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((x[:, None] - cent[None]) ** 2).sum(-1), 1)
        cent = np.array([x[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
    return lab


def decompose(mesh, scale: float, k: int) -> list[np.ndarray]:
    """Convex pieces covering the part, in the file frame (m). CoACD when installed (exact shape); otherwise k-means
    clusters of surface points, each hulled: a little larger than the part, never smaller."""
    try:
        import coacd

        parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices) * scale, np.asarray(mesh.faces)), threshold=0.05)
        return [hull(np.asarray(v, float)) for v, _ in parts]
    except ImportError:
        pass
    pts = surface_points(mesh, scale, spacing=0.001)
    if k <= 1 or len(pts) < 8 * k:
        return [hull(pts)]
    sub = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 6000), replace=False)]
    lab = _kmeans(sub, k)
    cent = np.array([sub[lab == j].mean(0) for j in range(k) if (lab == j).any()])
    full = np.argmin(((pts[:, None] - cent[None]) ** 2).sum(-1), 1)
    return [hull(pts[full == j]) for j in range(len(cent)) if (full == j).sum() >= 4]


def prepare(part: Part, collision_pieces: list[np.ndarray] | None = None) -> Part:
    """Fill ``points`` and ``pieces`` (body frame)."""
    mesh = load_mesh(part.mesh)
    part.points = part.pose.apply(surface_points(mesh, part.scale))
    if part.collision == "none":
        part.pieces = []
    elif part.collision == "hull":
        part.pieces = [part.pose.apply(hull(np.asarray(mesh.vertices, float) * part.scale))]
    elif isinstance(part.collision, list):
        part.pieces = [part.pose.apply(hull(np.asarray(load_mesh(Path(f)).vertices, float) * part.scale))
                       for f in part.collision]
    else:
        part.pieces = [part.pose.apply(p) for p in (collision_pieces or decompose(mesh, part.scale, part.hulls))]
    return part


# ------------------------------------------------------------------------------------------- the hinge
@lru_cache(maxsize=1)
def stock_arm() -> dict:
    """The stock arm's gripper hinge and twin tool site, read from so101_sim's vendored so101.xml."""
    import mujoco

    from .._sim_path import sim_root

    root = sim_root()
    if root is None:
        raise ImportError("so101_sim not found (set SO101_SIM_ROOT)")
    xml = root / "so101_sim" / "assets" / "vendor" / "robotstudio_so101" / "so101.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    b, j, s = m.body("moving_jaw_so101_v1"), m.joint("gripper"), m.site("gripperframe")
    if m.body(b.parentid[0]).name != "gripper":
        raise ValueError("so101.xml: the moving jaw is not a child of the gripper body")
    return {"assets": xml.parent / "assets", "jaw_pose": Pose(b.pos.copy(), b.quat.copy()),
            "axis": j.axis.copy(), "hinge": j.pos.copy(), "range": tuple(float(v) for v in j.range),
            "twin_site": s.pos.copy(), "twin_site_quat": s.quat.copy()}


def moving_to_gripper(points: np.ndarray, angle: float) -> np.ndarray:
    """Points in the moving-jaw frame -> the gripper frame, with the hinge at ``angle``."""
    a = stock_arm()
    ax = a["axis"] / np.linalg.norm(a["axis"])
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    p = (np.asarray(points, float).reshape(-1, 3) - a["hinge"]) @ R.T + a["hinge"]
    return a["jaw_pose"].apply(p)


def gripper_to_moving(points: np.ndarray, angle: float) -> np.ndarray:
    a = stock_arm()
    ax = a["axis"] / np.linalg.norm(a["axis"])
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    Rb = quat_to_mat(a["jaw_pose"].quat)
    p = (np.asarray(points, float).reshape(-1, 3) - a["jaw_pose"].pos) @ Rb
    return (p - a["hinge"]) @ R + a["hinge"]


# ------------------------------------------------------------------------------------------- measuring
def _fingers(parts: list[Part], on: str) -> np.ndarray:
    pts = [p.points for p in parts if p.on == on and p.finger]
    if not pts:
        raise ValueError(f"no {on} finger part (mark at least one {on} part with finger: true)")
    return np.concatenate(pts)


def closing_angle(parts: list[Part], open_rad: float, lo: float = -1.2, step: float = 0.002) -> float:
    """The hinge angle where the fingertips first come within TOUCH_M, closing from ``open_rad``."""
    from scipy.spatial import cKDTree

    fixed, moving = _fingers(parts, "fixed"), _fingers(parts, "moving")
    z_end = float(min(fixed[:, 2].min(), moving_to_gripper(moving, open_rad)[:, 2].min()))
    tree = cKDTree(fixed[fixed[:, 2] < z_end + TIP_ZONE_M])
    prev = open_rad
    for a in np.arange(open_rad, lo, -step):
        mv = moving_to_gripper(moving, a)
        mv = mv[mv[:, 2] < z_end + TIP_ZONE_M]
        if len(mv) and tree.query(mv, distance_upper_bound=0.01)[0].min() < TOUCH_M:
            return float(prev)
        prev = float(a)
    raise ValueError(f"the fingers never touch between {open_rad:.2f} and {lo:.2f} rad: give closed_rad in "
                     "gripper.json")


def finger_faces(parts: list[Part], closed: float) -> dict:
    """At the closed angle: finger end z, tool point (station), inner-face x of each finger at the tool height."""
    fixed = _fingers(parts, "fixed")
    moving = moving_to_gripper(_fingers(parts, "moving"), closed)
    z_end = float(min(fixed[:, 2].min(), moving[:, 2].min()))
    z_tcp = z_end + TCP_SETBACK_M

    def sl(P):
        out = P[np.abs(P[:, 2] - z_tcp) < 0.0015]
        if not len(out):
            raise ValueError(f"no finger surface at the tool height z = {z_tcp * 1000:.1f} mm")
        return out

    fs, ms = sl(fixed), sl(moving)
    side = np.sign(ms[:, 0].mean() - fs[:, 0].mean()) or 1.0    # the moving finger's side of the fixed one, along x
    xf = float(fs[:, 0].max() if side > 0 else fs[:, 0].min())
    xm = float(ms[:, 0].min() if side > 0 else ms[:, 0].max())
    y = float(np.concatenate([fs, ms])[:, 1].mean())
    return {"z_end": z_end, "z_tcp": z_tcp, "x_fixed": xf, "x_moving": xm, "y": y, "side": float(side)}


@lru_cache(maxsize=1)
def stock_faces() -> dict:
    """The same measurements on the stock jaws (the reference the twin's tool point was tuned on)."""
    a = stock_arm()
    parts = []
    for on, (mesh, _, _) in STOCK_MESH.items():
        p = Part(f"stock_{on}", on, a["assets"] / f"{mesh}.stl", 1.0, stock_mesh_pose(on), collision="none")
        parts.append(prepare(p))
    closed = closing_angle(parts, a["range"][1])
    return {**finger_faces(parts, closed), "closed": closed}


def analyze(parts: list[Part], closed_rad: float | None = None, open_rad: float | None = None) -> dict:
    a = stock_arm()
    open_rad = a["range"][1] if open_rad is None else open_rad
    closed = closing_angle(parts, open_rad) if closed_rad is None else float(closed_rad)
    f, s = finger_faces(parts, closed), stock_faces()
    tcp = np.array([(f["x_fixed"] + f["x_moving"]) / 2, f["y"], f["z_tcp"]])
    twin = a["twin_site"] + np.array([f["x_fixed"] - s["x_fixed"], 0.0, f["z_end"] - s["z_end"]])
    # each sphere just behind its finger's inner face (as grippers/finray/build_geometry.py placed them)
    sph_fixed = np.array([f["x_fixed"] - f["side"] * SPHERE_R, f["y"], f["z_tcp"]])
    sph_moving = gripper_to_moving(np.array([[f["x_moving"] + f["side"] * SPHERE_R, f["y"], f["z_tcp"]]]), closed)[0]
    return {"closed_rad": closed, "open_rad": open_rad, "tcp_in_gripper": tcp, "twin_tool_point": twin,
            "gap_spheres": {"r": SPHERE_R, "fixed_in_gripper": sph_fixed, "moving_in_jaw": sph_moving},
            "faces": f, "stock_faces": s}
