"""Depth estimators: calibrated RGB views -> metric depth and world point clouds. Harness-neutral.

The rig has no depth camera. ``DA3Depth`` (Depth Anything 3) fills the gap:

- ``mode="posed"``: all views go in together with their calibrated poses and intrinsics; depth comes out metric.
- ``mode="single"``: each view alone; its depth (right up to scale and offset) is made metric by a RANSAC fit to
  the table top, a known plane (z = 0).

Either way the table fit is applied as a final check-and-correct step (``table_fit=True``).

The geometry lives in ``so101_adapter.depth``; this module only wraps it for tools. The model needs torch and
``depth_anything_3`` (or transformers for DA2), so it loads lazily: importing this module is free.

    est = make_depth("da3")                      # env SO101_DEPTH / SO101_DEPTH_MODEL
    cloud = depth_cloud(robot, est, cameras=("left_wrist", "right_wrist"), mask_fn=...)
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .. import depth as D


@runtime_checkable
class DepthEstimator(Protocol):
    name: str

    def estimate(self, views: Sequence[D.View]) -> list[np.ndarray]:
        """Camera-z depth (H, W) in metres for each undistorted view; NaN where unknown."""


class DA3Depth:
    name = "da3"

    def __init__(self, model_id: str | None = None, *, mode: str = "posed", table_fit: bool = True,
                 device: str | None = None):
        self.model_id = model_id or os.environ.get("SO101_DEPTH_MODEL") or D.DA3_DEFAULT
        self.mode, self.table_fit, self.device = mode, table_fit, device
        self._model = None

    @property
    def model(self) -> D.DA3:
        if self._model is None:
            self._model = D.DA3(self.model_id, device=self.device)
        return self._model

    def estimate(self, views: Sequence[D.View]) -> list[np.ndarray]:
        views = list(views)
        raw = self.model.posed(views) if self.mode == "posed" and len(views) > 1 else [self.model.single(v) for v in views]
        if not self.table_fit:
            return raw
        out = []
        for v, z in zip(views, raw):
            try:
                out.append(D.fit_table(v, z, "depth").apply(z))
            except ValueError:           # not enough table in view: keep the model's own scale
                out.append(z)
        return out


class DA2Depth:
    """Depth Anything V2 (transformers), single view + table fit. For comparison with DA3."""
    name = "da2"

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", device=None):
        self.model_id, self.device, self._model = model_id, device, None

    def estimate(self, views):
        if self._model is None:
            self._model = D.DA2(self.model_id, device=self.device)
        out = []
        for v in views:
            raw = self._model.single(v)
            out.append(D.fit_table(v, raw, self._model.kind).apply(raw))
        return out


def make_depth(kind: str | None = None, **kw) -> DepthEstimator | None:
    """``none`` (default: carving-only perception), ``da3``, ``da3-single`` or ``da2``."""
    kind = (kind or os.environ.get("SO101_DEPTH") or "none").lower()
    if kind in ("none", "off", ""):
        return None
    if kind == "da3":
        return DA3Depth(**kw)
    if kind == "da3-single":
        return DA3Depth(mode="single", **kw)
    if kind == "da2":
        return DA2Depth(**kw)
    raise ValueError(f"unknown depth estimator {kind!r}: none | da3 | da3-single | da2")


@dataclass
class DepthCloud:
    scene: np.ndarray                  # (N, 3) world points of everything seen (arms excluded if masked out)
    target: np.ndarray                 # (M, 3) world points inside the target masks
    views: list[D.View]
    depths: list[np.ndarray]

    @property
    def best_view(self) -> D.View:
        """The view that saw the most target points (express a cloud in it for view-trained grasp nets)."""
        return self.views[0]


SCAN_OFFSETS = ((0.03, 0.0), (0.0, 0.03), (-0.03, 0.0), (0.0, -0.03), (0.0, 0.0))   # hover offsets (m); centre last


def wrist_scan_cloud(robot, estimator: DepthEstimator, arm: str, xy, *, height_m: float = 0.10,
                     radius_m: float = 0.12, target_radius_m: float = 0.06, min_z_m: float = 0.005) -> DepthCloud:
    """The measured recipe (benchmarks/grasp_eval.py): hover ``arm``'s wrist camera fingers-down at 5 points around
    ``xy`` (a carved estimate), estimate posed depth over those views, drop the robot's own pixels, keep the scene
    within ``radius_m`` and call everything above the table within ``target_radius_m`` the target.
    MOVES THE ARM. Views are ordered with the centre view first (express clouds in it for Contact-GraspNet)."""
    from ..kinematics import Pose5D

    cam = f"{arm}_wrist"
    views, drops = [], []
    for dx, dy in SCAN_OFFSETS:
        r = robot.move_tool(arm, Pose5D((float(xy[0]) + dx, float(xy[1]) + dy, height_m), 90.0, None))
        if not r.ok:
            continue
        v = D.undistort(robot.camera(cam), robot.frame(cam))
        views.append(v)
        self_mask = getattr(robot, "self_mask", None)
        drops.append(self_mask(v) if callable(self_mask) else None)
    if not views:
        raise ValueError(f"wrist scan: {arm} could not hover above {np.round(xy, 3).tolist()}")
    depths = estimator.estimate(views)
    pts = np.concatenate([D.points(v, z, mask=None if m is None else ~m, stride=2)
                          for v, z, m in zip(views, depths, drops)])
    xy = np.asarray(xy, float)[:2]
    near = np.linalg.norm(pts[:, :2] - xy, axis=1)
    scene = pts[(near < radius_m) & (pts[:, 2] > -0.01) & (pts[:, 2] < 0.15)]
    near = np.linalg.norm(scene[:, :2] - xy, axis=1)
    target = scene[(scene[:, 2] > min_z_m) & (near < target_radius_m)]
    return DepthCloud(scene, target, views[::-1], depths[::-1])


def depth_cloud(robot, estimator: DepthEstimator, *, cameras: Sequence[str],
                target_mask: Callable[[D.View], np.ndarray | None] | None = None,
                exclude_mask: Callable[[D.View], np.ndarray | None] | None = None, stride: int = 2) -> DepthCloud:
    """Metric world point clouds from the robot's RGB cameras.

    ``target_mask(view)``: bool mask of the object in that UNDISTORTED view (segment ``view.rgb``), or None.
    ``exclude_mask(view)``: pixels to drop everywhere (e.g. the robot's own links)."""
    views = [D.undistort(robot.camera(c), robot.frame(c)) for c in cameras]
    depths = estimator.estimate(views)
    scene, target, counts = [], [], []
    for v, z in zip(views, depths):
        drop = exclude_mask(v) if exclude_mask else None
        scene.append(D.points(v, z, mask=None if drop is None else ~drop, stride=stride))
        m = target_mask(v) if target_mask else None
        if m is not None and m.any():
            keep = m if drop is None else (m & ~drop)
            target.append(D.points(v, z, mask=keep, stride=1))
            counts.append(len(target[-1]))
        else:
            counts.append(0)
    order = np.argsort(counts)[::-1]
    return DepthCloud(np.concatenate(scene) if scene else np.zeros((0, 3)),
                      np.concatenate(target) if target else np.zeros((0, 3)),
                      [views[i] for i in order], [depths[i] for i in order])
