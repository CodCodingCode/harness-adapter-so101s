"""Grasp proposals for the SO-101 from Contact-GraspNet (the PyTorch port) on RGB-only point clouds.

Contact-GraspNet predicts 6-DoF grasps for a Franka hand from a point cloud (here: Depth Anything 3 depth from
posed wrist/overhead views, see ``depth.py``). The SO-101 is a 5-DoF arm, so each grasp is turned into a
``move_tool`` target (centre between the fingertips, pitch, jaw yaw) and kept only if the arm can do it:

- the approach must lie in the arm's vertical plane through its base (a 5-DoF arm cannot tilt sideways), unless it
  is nearly straight down, where the plane does not matter;
- the jaws must open wide enough (SO-101 fingertips open to ~0.105 m);
- the twin's IK must reach it.

Needs torch (``.venv-vision``) and a contact_graspnet_pytorch checkout with its checkpoints (NVIDIA's
non-commercial licence, so it is not bundled here). ``GraspNet(root)`` finds it from, in order: the ``root``
argument, ``CONTACT_GRASPNET_ROOT``, or an installed ``contact_graspnet_pytorch`` package (``pip install -e`` of
the checkout). Any copy works, e.g. ``.../ASPIRE/third_party/contact_graspnet_pytorch``.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .kinematics import Pose5D

GRIPPER_DEPTH_M = 0.1034          # Contact-GraspNet: grasp frame origin -> fingertip baseline, along the approach
SO101_MAX_GAP_M = 0.100           # fingertip opening at 80-100 units (station model), kept a little under the max
ARM_PLANE_TOL_DEG = 15.0          # approach azimuth vs the arm's plane, for non-vertical grasps
VERTICAL_PITCH_DEG = 75.0         # above this, the approach counts as straight down (any azimuth)
BASES = {"left": np.array([-0.116, -0.181]), "right": np.array([0.116, -0.181])}   # shoulder pan axes (world x, y)


def contact_graspnet_root(root: Path | str | None = None) -> Path:
    """The contact_graspnet_pytorch checkout (the folder with ``checkpoints/`` and ``Pointnet_Pointnet2_pytorch/``)."""
    import importlib.util

    candidates = [Path(root)] if root else []
    if os.environ.get("CONTACT_GRASPNET_ROOT"):
        candidates.append(Path(os.environ["CONTACT_GRASPNET_ROOT"]))
    spec = importlib.util.find_spec("contact_graspnet_pytorch")
    if spec and spec.origin:
        candidates.append(Path(spec.origin).resolve().parents[1])
    for c in candidates:
        if (c / "checkpoints" / "contact_graspnet" / "config.yaml").exists():
            return c
    raise FileNotFoundError(
        "Contact-GraspNet not found: set CONTACT_GRASPNET_ROOT to a contact_graspnet_pytorch checkout with its "
        f"checkpoints (tried {[str(c) for c in candidates] or 'nothing'})")


@dataclass
class Grasp:
    position: list[float]       # world centre between the fingertips (the move_tool point)
    pitch_deg: float            # approach angle below horizontal (90 = straight down)
    yaw_deg: float              # world yaw of the jaw-closing axis
    width_m: float              # predicted opening at the contacts
    score: float
    arm: str | None = None      # an arm that can do it (None: neither)
    why_not: str = ""

    def as_dict(self) -> dict:
        d = asdict(self)
        d["position"] = [round(float(v), 4) for v in self.position]
        for k in ("pitch_deg", "yaw_deg"):
            d[k] = round(float(d[k]), 1)
        d["width_m"], d["score"] = round(float(d["width_m"]), 4), round(float(d["score"]), 3)
        return d


class GraspNet:
    def __init__(self, root: Path | str | None = None):
        import torch
        import yaml

        import types

        sys.modules.setdefault("pyrender", types.ModuleType("pyrender"))   # only its training-scene renderer uses it
        if "in1d" not in np.__dict__:                                       # removed in NumPy 2; the vendored code uses it
            np.in1d = np.isin
        vendor = contact_graspnet_root(root)
        for p in (vendor / "Pointnet_Pointnet2_pytorch", vendor):
            if str(p) not in sys.path:
                sys.path.append(str(p))
        from contact_graspnet_pytorch.contact_grasp_estimator import GraspEstimator

        root = vendor / "checkpoints" / "contact_graspnet"
        cfg = yaml.safe_load((root / "config.yaml").read_text())
        cfg["DATA"]["classes"] = None
        self.torch = torch
        self.estimator = GraspEstimator(cfg)
        # The released weights were saved on CUDA; CheckpointIO.load has no map_location, so load them directly.
        state = torch.load(root / "checkpoints" / "model.pt", map_location=self.estimator.device, weights_only=False)
        self.estimator.model.load_state_dict(state["model"])
        self.estimator.model.eval()

    def predict(self, full_world: np.ndarray, segment_world: np.ndarray, world_from_view: np.ndarray,
                voxel_m: float = 0.0, passes: int = 3):
        """6-DoF grasps (N, 4, 4) in the world, scores (N,), contacts (N, 3), openings (N,). ``world_from_view``:
        an OpenCV-axes camera pose (z forward) to express the cloud in, as the network was trained on camera views."""
        if voxel_m:
            full_world, segment_world = voxel_downsample(full_world, voxel_m), voxel_downsample(segment_world, voxel_m)
        view_from_world = np.linalg.inv(world_from_view)
        to_view = lambda p: p @ view_from_world[:3, :3].T + view_from_world[:3, 3]
        with self.torch.no_grad():
            grasps, scores, contacts, widths = self.estimator.predict_scene_grasps(
                to_view(full_world).astype(np.float32), pc_segments={1: to_view(segment_world).astype(np.float32)},
                local_regions=True, filter_grasps=True, forward_passes=passes)
        g = np.asarray(grasps.get(1, np.zeros((0, 4, 4))), float).reshape(-1, 4, 4)
        if not len(g):
            return g, np.zeros(0), np.zeros((0, 3)), np.zeros(0)
        c = np.asarray(contacts[1], float).reshape(-1, 3)
        return (world_from_view @ g, np.asarray(scores[1], float).ravel(),
                c @ world_from_view[:3, :3].T + world_from_view[:3, 3], np.asarray(widths[1], float).ravel())


def to_so101(grasps_world: np.ndarray, scores: np.ndarray, widths: np.ndarray, kinematics: dict | None = None,
             arms=("left", "right")) -> list[Grasp]:
    """SO-101 move_tool targets from Contact-GraspNet grasps, best first; ``arm`` is None for ones no arm can do."""
    out = []
    for G, s, w in zip(grasps_world, scores, widths):
        approach, jaw = G[:3, 2], G[:3, 0]
        centre = G[:3, 3] + GRIPPER_DEPTH_M * approach
        pitch = math.degrees(math.asin(float(np.clip(-approach[2], -1, 1))))
        yaw = math.degrees(math.atan2(jaw[1], jaw[0]))
        g = Grasp(centre.tolist(), pitch, yaw, float(w), float(s))
        if pitch < 0:
            g.why_not = "approaches from below"
        elif w > SO101_MAX_GAP_M:
            g.why_not = f"needs {w * 1000:.0f} mm of opening"
        else:
            reasons = []
            for arm in arms:
                if pitch < VERTICAL_PITCH_DEG:            # tilted approach: must point away from this arm's base
                    az = math.degrees(math.atan2(approach[1], approach[0]))
                    d = centre[:2] - BASES[arm]
                    plane = math.degrees(math.atan2(d[1], d[0]))
                    off = abs((az - plane + 180) % 360 - 180)
                    if off > ARM_PLANE_TOL_DEG:
                        reasons.append(f"{arm}: approach {off:.0f} deg out of its plane")
                        continue
                if kinematics is not None:
                    res = kinematics[arm].solve(Pose5D(tuple(centre), pitch, yaw), random_restarts=4)
                    if not res.ok:
                        reasons.append(f"{arm}: {res.reason}")
                        continue
                g.arm = arm
                break
            g.why_not = "" if g.arm else "; ".join(reasons)
        out.append(g)
    out.sort(key=lambda g: (g.arm is None, -g.score))
    return out


def voxel_downsample(points: np.ndarray, voxel_m: float = 0.003) -> np.ndarray:
    """One point (the mean) per voxel: an even density, so a small object is not drowned out by the table when
    Contact-GraspNet samples its fixed number of points."""
    if not len(points):
        return points
    keys = np.floor(points / voxel_m).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inv.ravel(), points)
    return sums / counts[:, None]


def top_down(segment_world: np.ndarray, table_z: float = 0.0) -> Grasp | None:
    """Geometric grasp: straight down, at half the object's height, jaws closing across the narrow side of its
    footprint's minimum-area rectangle (for a square footprint: across a face)."""
    import cv2

    if len(segment_world) < 20:
        return None
    xy = segment_world[:, :2].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy * 1000.0)          # mm, for OpenCV's integer-ish tolerances
    a = math.radians(ang)
    side_w = np.array([math.cos(a), math.sin(a)])                 # direction of the rectangle's "w" side
    narrow, width = (side_w, w) if w <= h else (np.array([-side_w[1], side_w[0]]), h)
    top = float(np.percentile(segment_world[:, 2], 95))
    z = table_z + 0.5 * (top - table_z)
    return Grasp([cx / 1000.0, cy / 1000.0, z], 90.0, math.degrees(math.atan2(narrow[1], narrow[0])), width / 1000.0, 1.0)
