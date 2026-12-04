"""Metric depth from the RGB cameras: there is no depth camera on the rig.

Every camera image is first undistorted to a pinhole view with its calibrated lens model (``undistort``). Depth then
comes from a learned model, in one of two ways:

- **posed multi-view** (Depth Anything 3): the overhead and wrist views go in together with their calibrated poses
  and intrinsics. The model scales its depth to those poses, so the output is metric and consistent across views.
- **single view**: one image's prediction is right only up to scale (and offset). The table top is a known plane
  (z = 0), so every pixel whose ray lands on the table has a known true depth; a RANSAC fit to those pixels (objects
  and arms are the outliers) makes it metric (``fit_table``). The same fit checks the posed output.

``points`` turns a depth map into world points for grasp planning. Needs torch + transformers / depth_anything_3
(``.venv-vision``); the geometry here is numpy/OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .perception import CameraModel

TABLE_TOP_Z = 0.0
TABLE_RECT = (-0.5, 0.5, -0.243, 0.401)          # world x/y bounds of the table top (twin and rig)
DA3_DEFAULT = "depth-anything/DA3-BASE"


# ---------------------------------------------------------------------------------------------- pinhole views
@dataclass
class View:
    """An undistorted image with pinhole intrinsics K and its OpenCV-axes pose (world_from_camera)."""
    name: str
    rgb: np.ndarray
    K: np.ndarray
    world_from_camera: np.ndarray
    lens: CameraModel | None = field(default=None, repr=False)

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.shape[1], self.rgb.shape[0]

    @property
    def position(self) -> np.ndarray:
        return self.world_from_camera[:3, 3]

    @property
    def forward(self) -> np.ndarray:
        return self.world_from_camera[:3, 2]

    def rays(self, pixels) -> tuple[np.ndarray, np.ndarray]:
        """Origin (3,) and unit world directions (N, 3) through undistorted pixels."""
        pix = np.asarray(pixels, float).reshape(-1, 2)
        cam = np.column_stack([pix, np.ones(len(pix))]) @ np.linalg.inv(self.K).T
        dirs = cam @ self.world_from_camera[:3, :3].T
        return self.position.copy(), dirs / np.linalg.norm(dirs, axis=1, keepdims=True)

    def project(self, points_world) -> np.ndarray:
        """Undistorted pixels (N, 2) of world points."""
        pts = np.asarray(points_world, float).reshape(-1, 3)
        cam_from_world = np.linalg.inv(self.world_from_camera)
        c = pts @ cam_from_world[:3, :3].T + cam_from_world[:3, 3]
        uv = c @ self.K.T
        return uv[:, :2] / uv[:, 2:3]


def undistort(camera: CameraModel, rgb: np.ndarray) -> View:
    """Pinhole view of a delivered camera image (same K, lens distortion removed)."""
    if camera.rotation % 360:
        raise NotImplementedError(f"{camera.name}: rotated cameras are not supported yet")
    und = cv2.undistort(rgb, camera.K, camera.dist)
    return View(camera.name, und, camera.K.copy(), camera.world_from_camera.copy(), camera)


def pixel_grid(size: tuple[int, int], stride: int = 1) -> tuple[np.ndarray, tuple[int, int]]:
    w, h = size
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    return np.column_stack([us.ravel(), vs.ravel()]).astype(float), us.shape


def table_zcam(view: View, pixels: np.ndarray) -> np.ndarray:
    """True camera-z depth (m) of pixels whose ray hits the table top inside TABLE_RECT, else NaN."""
    origin, dirs = view.rays(pixels)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (TABLE_TOP_Z - origin[2]) / dirs[:, 2]
    hit = origin + dirs * t[:, None]
    x0, x1, y0, y1 = TABLE_RECT
    ok = (t > 0) & np.isfinite(t) & (hit[:, 0] > x0) & (hit[:, 0] < x1) & (hit[:, 1] > y0) & (hit[:, 1] < y1)
    return np.where(ok, t * (dirs @ view.forward), np.nan)


# ---------------------------------------------------------------------------------------------- table fit
@dataclass
class TableFit:
    kind: str                      # "depth": z = a*raw + b ; "inverse": 1/z = a*raw + b (disparity-like models)
    a: float
    b: float
    inliers: int
    samples: int
    rms_m: float                   # table residual of the inliers (camera-z metres)

    def apply(self, raw: np.ndarray) -> np.ndarray:
        if self.kind == "depth":
            return self.a * raw + self.b
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = self.a * raw + self.b
            return np.where(inv > 1e-6, 1.0 / inv, np.nan)


def fit_table(view: View, raw: np.ndarray, kind: str = "depth", *, stride: int = 4, inlier_m: float = 0.004,
              iters: int = 300, seed: int = 0, exclude: np.ndarray | None = None, scale_only: bool = False) -> TableFit:
    """RANSAC fit of a raw prediction to the table plane's known depth. ``exclude``: (H, W) bool mask of pixels
    known not to be table. ``scale_only``: fit z = a*raw (b = 0), for outputs that are already depth up to scale."""
    pix, _ = pixel_grid(view.size, stride)
    u, v = pix[:, 0].astype(int), pix[:, 1].astype(int)
    z_true = table_zcam(view, pix)
    x = raw[v, u].astype(float)
    ok = np.isfinite(z_true) & np.isfinite(x) & (x > 0 if kind == "depth" else True)
    if exclude is not None:
        ok &= ~exclude[v, u]
    x, z_true = x[ok], z_true[ok]
    if len(x) < 50:
        raise ValueError(f"{view.name}: only {len(x)} table pixels in view; cannot calibrate depth")
    y = z_true if kind == "depth" else 1.0 / z_true

    def model_z(a, b, xs):
        if kind == "depth":
            return a * xs + b
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = a * xs + b
            return np.where(inv > 1e-6, 1.0 / inv, np.inf)

    def solve(idx):
        if scale_only:
            return float(np.dot(x[idx], y[idx]) / max(np.dot(x[idx], x[idx]), 1e-12)), 0.0
        A = np.column_stack([x[idx], np.ones(len(idx))])
        a, b = np.linalg.lstsq(A, y[idx], rcond=None)[0]
        return float(a), float(b)

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        idx = rng.choice(len(x), 1 if scale_only else 2, replace=False)
        if not scale_only and abs(x[idx[0]] - x[idx[1]]) < 1e-9:
            continue
        a, b = solve(idx)
        inl = np.abs(model_z(a, b, x) - z_true) < inlier_m
        if best is None or inl.sum() > best.sum():
            best = inl
    for _ in range(2):                                   # least squares on the inliers, then re-select once
        a, b = solve(np.flatnonzero(best))
        best = np.abs(model_z(a, b, x) - z_true) < inlier_m
    res = model_z(a, b, x[best]) - z_true[best]
    return TableFit(kind, a, b, int(best.sum()), int(len(x)), float(np.sqrt(np.mean(res ** 2))) if best.any() else np.inf)


def points(view: View, z_cam: np.ndarray, mask: np.ndarray | None = None, stride: int = 1) -> np.ndarray:
    """World points (N, 3) of the pixels in ``mask`` (all pixels if None) from camera-z depth."""
    pix, _ = pixel_grid(view.size, stride)
    u, v = pix[:, 0].astype(int), pix[:, 1].astype(int)
    keep = np.isfinite(z_cam[v, u]) & (z_cam[v, u] > 0)
    if mask is not None:
        keep &= mask[v, u]
    origin, dirs = view.rays(pix[keep])
    r = z_cam[v[keep], u[keep]] / (dirs @ view.forward)
    return origin + dirs * r[:, None]


# ---------------------------------------------------------------------------------------------- models
def _resize(depth: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(depth.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)


class DA3:
    """Depth Anything 3. ``single`` = one view, depth up to scale (DA3METRIC-*: focal * out / 300 metres);
    ``posed`` = several views with their calibrated poses and intrinsics, depth in metres."""

    def __init__(self, model_id: str = DA3_DEFAULT, device: str | None = None):
        import sys
        import types

        import torch

        sys.modules.setdefault("pycolmap", types.ModuleType("pycolmap"))   # only its COLMAP export uses it
        from depth_anything_3.api import DepthAnything3

        self.model_id = model_id
        self.metric = "metric" in model_id.lower()
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cuda" if torch.cuda.is_available() else "cpu")
        self.model = DepthAnything3.from_pretrained(model_id).to(self.device).eval()

    def single(self, view: View) -> np.ndarray:
        pred = self.model.inference([view.rgb])
        depth = _resize(pred.depth[0], view.size)
        if self.metric:     # README: metres = focal * output / 300, focal in pixels at the model's working size
            scale = pred.depth.shape[2] / view.size[0]
            depth = depth * float(np.mean([view.K[0, 0], view.K[1, 1]])) * scale / 300.0
        return depth

    def posed(self, views: list[View]) -> list[np.ndarray]:
        w2c = np.stack([np.linalg.inv(v.world_from_camera) for v in views]).astype(np.float32)
        K = np.stack([v.K for v in views]).astype(np.float32)
        pred = self.model.inference([v.rgb for v in views], extrinsics=w2c, intrinsics=K,
                                    align_to_input_ext_scale=True)
        return [_resize(pred.depth[i], v.size) for i, v in enumerate(views)]


class DA2:
    """Depth Anything V2 (transformers), for comparison. Metric-* checkpoints output metres; the others output
    relative inverse depth (fit with kind="inverse")."""

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
                 device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.model_id = model_id
        self.kind = "depth" if "metric" in model_id.lower() else "inverse"
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    def single(self, view: View) -> np.ndarray:
        torch = self.torch
        inputs = {k: t.to(self.device) for k, t in self.processor(images=view.rgb, return_tensors="pt").items()}
        with torch.no_grad():
            pred = self.model(**inputs).predicted_depth
        return _resize(pred[0].float().cpu().numpy(), view.size)


# ---------------------------------------------------------------------------------------------- ray casting (twin)
VISIBLE_GROUPS = np.array([1, 1, 1, 0, 0, 0], np.uint8)       # geom groups the renderer draws


def raycast(model, data, view: View, stride: int = 1, skip_m: float = 0.005):
    """Camera-z depth (H, W) and geom id (H, W, -1 = nothing) of each undistorted pixel in a MuJoCo scene (the
    twin): true depth for evaluation, and which pixels see the robot itself. Rays start ``skip_m`` out to clear
    the lens housing."""
    import mujoco

    pix, _ = pixel_grid(view.size, stride)
    origin, dirs = view.rays(pix)
    gid = np.full(len(dirs), -1, np.int32)
    dist = np.full(len(dirs), -1.0)
    pnt = np.ascontiguousarray(origin, dtype=np.float64)
    for i in range(0, len(dirs), 20000):
        sl = slice(i, i + 20000)
        n = len(dirs[sl])
        g, dd = np.zeros(n, np.int32), np.zeros(n, np.float64)
        mujoco.mj_multiRay(model, data, pnt, np.ascontiguousarray(dirs[sl], dtype=np.float64).ravel(), VISIBLE_GROUPS,
                           1, -1, g, dd, None, n, 5.0)
        gid[sl], dist[sl] = g, dd
    for k in np.flatnonzero((dist >= 0) & (dist < skip_m)):    # hit the housing: cast again from just past it
        g = np.zeros(1, np.int32)
        dk = mujoco.mj_ray(model, data, pnt + dirs[k] * skip_m, dirs[k], VISIBLE_GROUPS, 1, -1, g)
        dist[k], gid[k] = (dk + skip_m, g[0]) if dk >= 0 else (-1.0, -1)
    z = np.where(dist > 0, dist * (dirs @ view.forward), np.nan)
    w, h = view.size
    Z, G = np.full((h, w), np.nan, np.float32), np.full((h, w), -1, np.int32)
    u, v = pix[:, 0].astype(int), pix[:, 1].astype(int)
    Z[v, u], G[v, u] = z, np.where(dist > 0, gid, -1)
    if stride > 1:                                              # fill the skipped pixels (nearest)
        import cv2
        Z = cv2.resize(Z[::stride, ::stride], (w, h), interpolation=cv2.INTER_NEAREST)
        G = cv2.resize(G[::stride, ::stride].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    return Z, G


def robot_geoms(model, prefixes=("left_", "right_")) -> np.ndarray:
    """Geom ids on the arms' bodies (the robot itself, in a wrist or overhead view)."""
    import mujoco

    bodies = {b for b in range(model.nbody)
              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(prefixes)}
    return np.array([g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies], np.int32)


def robot_pixels(model, data, camera: CameraModel, size: tuple[int, int], stride: int = 3,
                 dilate_px: int = 3) -> np.ndarray:
    """(H, W) bool: pixels of a camera's DELIVERED image (native, distorted, as frame()/render() return it) that
    see the robot itself, ray-cast through the calibrated model at the arms' current joints. ``size`` = (W, H).

    Colour segmentation needs this: a wrist camera always sees its own jaws, and the dark Fin-Ray blades pass
    the "grey"/"black" test, so they win as the largest blob (2026-12-03: a parked left gripper was located as
    the grey box). ``self_mask`` is the same for undistorted depth views."""
    import cv2
    import mujoco

    w, h = size
    pix, shape = pixel_grid((w, h), stride)
    origin, dirs = camera.rays(pix)
    n = len(dirs)
    gid, dist = np.zeros(n, np.int32), np.zeros(n, np.float64)
    mujoco.mj_multiRay(model, data, np.ascontiguousarray(origin, dtype=np.float64),
                       np.ascontiguousarray(dirs, dtype=np.float64).ravel(), VISIBLE_GROUPS, 1, -1, gid, dist,
                       None, n, 5.0)
    hit = ((dist >= 0) & np.isin(gid, robot_geoms(model))).astype(np.uint8).reshape(shape)
    mask = cv2.resize(hit, (w, h), interpolation=cv2.INTER_NEAREST)
    if dilate_px:
        mask = cv2.dilate(mask, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
    return mask.astype(bool)


def self_mask(model, data, view: View, stride: int = 2, dilate_px: int = 6) -> np.ndarray:
    """(H, W) bool: pixels that see the robot itself, from the twin at the arms' current joints (dilated a little
    so depth bleeding at the robot's edges is dropped too)."""
    import cv2

    _, G = raycast(model, data, view, stride)
    mask = np.isin(G, robot_geoms(model)).astype(np.uint8)
    if dilate_px:
        mask = cv2.dilate(mask, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
    return mask.astype(bool)
