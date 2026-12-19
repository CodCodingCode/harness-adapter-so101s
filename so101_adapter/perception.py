"""RGB-only perception for the SO-101 rig: calibrated cameras, colour masks, 3D without depth.

The rig has three plain RGB cameras (overhead + one per wrist) and no depth sensor. 3D comes from
geometry instead:

- ``CameraModel``: the calibrated pinhole + 5-coefficient OpenCV lens of each camera (the same
  numbers the real cameras were calibrated with), posed in the world. Projects points and casts rays.
- ``segment_color``: HSV masks for named colours (no GPU). SAM3 masks work the same way when a
  SAM3 service is available; anything that yields a boolean mask can feed ``localize``.
- ``localize``: silhouette carving. An object resting on the table with known height occupies
  footprint x [table, table + height]. A table cell belongs to the footprint only if its vertical
  column projects inside the object's mask in every camera that sees the object. One oblique view
  already pins the footprint (the column's foot rules out cells toward the camera, its top rules out
  cells behind); more views tighten it. Yaw and extents come from the footprint's min-area rectangle.
- ``triangulate``: least-squares intersection of rays, for when the height is unknown.

Pixel convention: (u, v) = (column, row) of the delivered image, origin top-left.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------------------------------------- cameras
@dataclass(frozen=True)
class CameraModel:
    name: str
    width: int                 # raw sensor image (before rotation)
    height: int
    K: np.ndarray
    dist: np.ndarray
    rotation: int              # CCW degrees applied to the raw image to produce the delivered image
    world_from_camera: np.ndarray  # 4x4, OpenCV camera axes (x right, y down, z forward)

    @classmethod
    def from_metadata(cls, name: str, md: dict) -> CameraModel:
        w, h = md["resolution_wh"]
        return cls(name, int(w), int(h), np.asarray(md["intrinsic_matrix_before_rotation"], float),
                   np.asarray(md["distortion_opencv_k1_k2_p1_p2_k3"], float), int(md["rotation_ccw_degrees"]),
                   np.asarray(md["world_from_camera_opencv_before_rotation"], float))

    @property
    def image_size(self) -> tuple[int, int]:
        """(width, height) of the delivered (rotated) image."""
        return (self.height, self.width) if self.rotation in (90, 270) else (self.width, self.height)

    @property
    def position(self) -> np.ndarray:
        return self.world_from_camera[:3, 3].copy()

    @property
    def forward(self) -> np.ndarray:
        return self.world_from_camera[:3, 2].copy()

    # rotation bookkeeping: np.rot90(raw, k) turns raw (u, v) into delivered coordinates
    def _raw_to_delivered(self, uv: np.ndarray) -> np.ndarray:
        u, v = uv[:, 0].copy(), uv[:, 1].copy()
        w, h = self.width, self.height
        for _ in range((self.rotation // 90) % 4):
            u, v, w, h = v, (w - 1) - u, h, w
        return np.stack([u, v], axis=1)

    def _delivered_to_raw(self, uv: np.ndarray) -> np.ndarray:
        u, v = uv[:, 0].copy(), uv[:, 1].copy()
        w, h = self.image_size
        for _ in range((self.rotation // 90) % 4):
            u, v, w, h = (h - 1) - v, u, h, w
        return np.stack([u, v], axis=1)

    def project(self, points_world) -> tuple[np.ndarray, np.ndarray]:
        """Delivered-image pixels (N, 2) of world points, and a mask of points in front of the camera."""
        pts = np.asarray(points_world, float).reshape(-1, 3)
        camera_from_world = np.linalg.inv(self.world_from_camera)
        cam = pts @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
        front = cam[:, 2] > 1e-3
        rvec, _ = cv2.Rodrigues(camera_from_world[:3, :3])
        uv, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), rvec, camera_from_world[:3, 3], self.K, self.dist)
        return self._raw_to_delivered(uv.reshape(-1, 2)), front

    def rays(self, pixels) -> tuple[np.ndarray, np.ndarray]:
        """Camera origin (3,) and unit world directions (N, 3) through delivered-image pixels."""
        uv = self._delivered_to_raw(np.asarray(pixels, float).reshape(-1, 2))
        norm = cv2.undistortPointsIter(uv.reshape(-1, 1, 2), self.K, self.dist, None, None,
                                       (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-9)).reshape(-1, 2)
        dirs = np.column_stack([norm, np.ones(len(norm))]) @ self.world_from_camera[:3, :3].T
        return self.position, dirs / np.linalg.norm(dirs, axis=1, keepdims=True)

    def pixels_to_plane(self, pixels, z: float) -> np.ndarray:
        """Intersect pixel rays with the horizontal plane at height z (NaN rows if parallel/behind)."""
        origin, dirs = self.rays(pixels)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - origin[2]) / dirs[:, 2]
        t[(t <= 0) | ~np.isfinite(t)] = np.nan
        return origin + dirs * t[:, None]


# ---------------------------------------------------------------------------------------------- segmentation
# OpenCV HSV: H in 0..179. Ranges cover the sim colours and the real props (the real "red" cube is magenta-red).
COLOR_RANGES: dict[str, list[tuple[int, int]]] = {
    "red": [(0, 10), (165, 179)],
    "orange": [(8, 22)],
    "yellow": [(22, 38)],
    "green": [(40, 90)],
    "blue": [(95, 130)],
    "purple": [(130, 160)],
}


DARK_COLORS = ("grey", "gray", "dark", "black")   # the real rig's box: dark, unsaturated (no hue to key on)


def segment_color(rgb: np.ndarray, color: str, *, min_area: int = 40, min_saturation: float = 0.45,
                  min_value: float = 0.2, dark_max_value: float = 0.25, dark_max_saturation: float = 0.35) -> list[np.ndarray]:
    """Boolean instance masks (largest first) of pixels of a named colour (hue range, or dark for grey/black)."""
    if color not in COLOR_RANGES and color not in DARK_COLORS:
        raise ValueError(f"unknown colour {color!r}; choose from {sorted(COLOR_RANGES) + list(DARK_COLORS)}")
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]).astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    if color in DARK_COLORS:
        mask = ((v <= dark_max_value) & (s <= dark_max_saturation)).astype(np.uint8)
    else:
        hue = np.zeros(h.shape, bool)
        for lo, hi in COLOR_RANGES[color]:
            hue |= (h >= lo) & (h <= hi)
        mask = (hue & (s >= min_saturation) & (v >= min_value)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    order = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return [labels == i for i in order if stats[i, cv2.CC_STAT_AREA] >= min_area]


def mask_centroid(mask: np.ndarray) -> np.ndarray | None:
    vs, us = np.nonzero(mask)
    return None if len(us) == 0 else np.array([us.mean(), vs.mean()])


# ---------------------------------------------------------------------------------------------- 3D without depth
def triangulate(origins: Sequence[np.ndarray], directions: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    """Least-squares point closest to all rays, and the RMS ray distance (m)."""
    a, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in zip(origins, directions):
        d = d / np.linalg.norm(d)
        proj = np.eye(3) - np.outer(d, d)
        a += proj
        b += proj @ o
    point = np.linalg.solve(a, b)
    dist = [np.linalg.norm((np.eye(3) - np.outer(d, d) / (d @ d)) @ (point - o)) for o, d in zip(origins, directions)]
    return point, float(np.sqrt(np.mean(np.square(dist))))


@dataclass(frozen=True)
class Localization:
    ok: bool
    position: np.ndarray | None        # footprint centre at mid-height (world m)
    yaw_deg: float | None              # footprint rectangle yaw, in [-45, 45) for square footprints
    extents_m: np.ndarray | None       # (x', y', height) along the rectangle axes
    points: np.ndarray                 # (N, 3) carved column samples: a depth-free stand-in point cloud
    views: tuple[str, ...]
    method: str
    reason: str = ""
    diagnostics: dict = field(default_factory=dict)


def _dilate(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * pixels + 1,) * 2, np.uint8)).astype(bool)


def _inside(camera: CameraModel, mask: np.ndarray, points: np.ndarray, margin_px: int = 2) -> np.ndarray:
    """True where a point projects inside the mask.

    A point beyond an image edge that the mask TOUCHES says nothing (the object is cut there), so it
    counts as inside. Beyond an edge the mask does not reach, the object is fully in view on that
    side, so the point is outside it."""
    uv, front = camera.project(points)
    w, h = camera.image_size
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    m = margin_px
    touches = {"left": mask[:, :m + 1].any(), "right": mask[:, w - m - 1:].any(),
               "top": mask[:m + 1, :].any(), "bottom": mask[h - m - 1:, :].any()}
    beyond = {"left": u < m, "right": u >= w - m, "top": v < m, "bottom": v >= h - m}
    seen = front & ~(beyond["left"] | beyond["right"] | beyond["top"] | beyond["bottom"])
    out = np.zeros(len(points), bool)
    out[seen] = mask[v[seen], u[seen]]
    unknown = front & ~seen
    for side, past in beyond.items():
        if not touches[side]:
            unknown &= ~past
    out |= unknown
    return out


def _carve_cells(cells: np.ndarray, views, heights, tolerance_px: int) -> np.ndarray:
    """Table cells (N, 2) whose columns, sampled at ``heights``, project inside every view's (dilated) mask.

    Each test only projects the cells still standing: a cell's verdict depends on that cell alone, so this is the
    same as testing every cell at every height, with far fewer projections once most cells are carved away."""
    keep = np.ones(len(cells), bool)
    heights = list(heights)
    heights = heights[:1] + heights[-1:] + heights[1:-1]   # foot and top first: together they carve the most
    for cam, mask in views:
        loose = _dilate(mask, tolerance_px)
        for z in heights:
            idx = np.flatnonzero(keep)
            if len(idx) == 0:
                return keep
            keep[idx] = _inside(cam, loose, np.column_stack([cells[idx], np.full(len(idx), z)]))
    return keep


def _carved_area(cam: CameraModel, mask: np.ndarray, seeds: np.ndarray, table_z: float, height_m: float,
                 cell_m: float, tolerance_px: int) -> float:
    """Footprint area (m^2) that one view's mask carves on its own, on a coarse grid over its seed points."""
    cell = max(cell_m, 0.002)
    lo, hi = seeds[:, :2].min(axis=0) - 0.01, seeds[:, :2].max(axis=0) + 0.01
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], cell), np.arange(lo[1], hi[1], cell))
    cells = np.column_stack([gx.ravel(), gy.ravel()])
    keep = _carve_cells(cells, [(cam, mask)], np.linspace(table_z + 0.1 * height_m, table_z + 0.98 * height_m, 5),
                        tolerance_px)
    return float(keep.sum()) * cell ** 2


def localize(views: Sequence[tuple[CameraModel, np.ndarray]], *, height_m: float, table_z: float = 0.0,
             square: bool = True, expected_size_m: float | None = None, cell_m: float = 0.001,
             tolerance_px: int = 1, max_points: int = 4000) -> Localization:
    """Locate a table-resting object of known height from boolean masks in one or more cameras.

    Views with an empty mask are ignored (the object may be out of view or occluded there).
    ``expected_size_m`` (footprint edge, when known) lets it reject views cut by occluders.
    """
    views = [(cam, np.asarray(mask, bool)) for cam, mask in views if np.asarray(mask).any()]
    if not views:
        return Localization(False, None, None, None, np.zeros((0, 3)), (), "carving", "object not visible in any camera")
    top = table_z + height_m
    # Candidate region: union of every view's mask cast onto the table and top planes. A view whose mask spans
    # more than a table-top object could (a shadow or the robot caught by a dark/grey mask in a wrist camera)
    # is dropped, not allowed to sink the others.
    seeds, kept, dropped = [], [], []
    for cam, mask in views:
        vs, us = np.nonzero(mask)
        pick = np.linspace(0, len(us) - 1, min(len(us), 400)).astype(int)
        px = np.column_stack([us[pick], vs[pick]])
        pts = np.concatenate([cam.pixels_to_plane(px, z) for z in (table_z, top)])
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) == 0 or np.any(pts[:, :2].max(axis=0) - pts[:, :2].min(axis=0) > 0.4):
            dropped.append(cam.name)
            continue
        seeds.append(pts)
        kept.append((cam, mask))
    if not kept:
        return Localization(False, None, None, None, np.zeros((0, 3)), tuple(dropped), "carving",
                            "mask is too large to be one table-top object in every view (check the segmentation)")
    # Views that disagree on WHERE the object is (a dark blob elsewhere in a wrist camera): keep the most
    # plausible view and the views that overlap it. With a known size, plausible = the view's own carved footprint
    # area closest to the object's (independent of the object's yaw and the view's angle; the seed span was not:
    # a 10 cm box at yaw 8 deg spans 12 cm from the overhead camera, and lost to a 8 cm dark blob off the table,
    # 2026-12-03). Without one: the smallest span.
    spans = [float(np.max(p[:, :2].max(axis=0) - p[:, :2].min(axis=0))) for p in seeds]
    if expected_size_m:
        score = [abs(math.log(max(_carved_area(cam, mask, p, table_z, height_m, cell_m, tolerance_px), 1e-6)
                              / expected_size_m ** 2)) for (cam, mask), p in zip(kept, seeds)]
    else:
        score = spans
    best = int(np.argmin(score))
    blo, bhi = seeds[best][:, :2].min(axis=0) - 0.05, seeds[best][:, :2].max(axis=0) + 0.05
    chosen = [i for i, p in enumerate(seeds)
              if np.all(p[:, :2].max(axis=0) >= blo) and np.all(p[:, :2].min(axis=0) <= bhi)]
    dropped += [kept[i][0].name for i in range(len(kept)) if i not in chosen]
    views = [kept[i] for i in chosen]
    seeds = np.concatenate([seeds[i] for i in chosen])
    if len(seeds) == 0:
        return Localization(False, None, None, None, np.zeros((0, 3)), tuple(c.name for c, _ in views), "carving",
                            "mask rays never reach the table")
    lo, hi = seeds[:, :2].min(axis=0) - 0.01, seeds[:, :2].max(axis=0) + 0.01
    if np.any(hi - lo > 0.4):
        return Localization(False, None, None, None, np.zeros((0, 3)), tuple(c.name for c, _ in views), "carving",
                            "mask is too large to be one table-top object (check the segmentation)")
    xs, ys = np.arange(lo[0], hi[0], cell_m), np.arange(lo[1], hi[1], cell_m)
    gx, gy = np.meshgrid(xs, ys)
    cells = np.column_stack([gx.ravel(), gy.ravel()])
    heights = np.linspace(table_z + 0.1 * height_m, top - 0.02 * height_m, 5)

    def carve(subset) -> np.ndarray:
        return _carve_cells(cells, subset, heights, tolerance_px)

    # Each view alone, then all together. A view whose mask is cut by an occluder (the arm, very often)
    # carves away real footprint, so the joint result is used only while it still has the object's size.
    single = {cam.name: carve([(cam, mask)]) for cam, mask in views}
    joint = np.logical_and.reduce(list(single.values()))
    expected_area = None if expected_size_m is None else expected_size_m ** 2
    area = lambda keep: keep.sum() * cell_m ** 2  # noqa: E731
    names = tuple(c.name for c, _ in views)
    if joint.sum() >= 4 and (expected_area is None or area(joint) >= 0.6 * expected_area):
        keep, used = joint, names
    else:
        candidates = {n: k for n, k in single.items() if k.sum() >= 4}
        if not candidates:
            return Localization(False, None, None, None, np.zeros((0, 3)), names, "carving",
                                "no view yields a footprint (masks too small or inconsistent)")
        if expected_area is None:
            pick = max(candidates, key=lambda n: candidates[n].sum())
        else:
            pick = min(candidates, key=lambda n: abs(math.log(max(area(candidates[n]), 1e-9) / expected_area)))
        keep, used = candidates[pick], (pick,)
    footprint = cells[keep]
    rect = cv2.minAreaRect((footprint * 1000.0).astype(np.float32))
    (cx, cy), (w, l), angle = rect
    yaw = float(angle)
    if square:
        yaw = (yaw + 45.0) % 90.0 - 45.0
    center = np.array([cx / 1000.0, cy / 1000.0, table_z + height_m / 2])
    columns = np.repeat(footprint, len(heights), axis=0)
    points = np.column_stack([columns, np.tile(heights, len(footprint))])
    if len(points) > max_points:
        points = points[np.linspace(0, len(points) - 1, max_points).astype(int)]
    return Localization(True, center, yaw, np.array([w / 1000.0, l / 1000.0, height_m]), points, used, "carving",
                        diagnostics={"footprint_cells": int(len(footprint)), "cell_m": cell_m,
                                     "views_offered": list(names), "views_used": list(used),
                                     "per_view_area_cm2": {n: round(area(k) * 1e4, 2) for n, k in single.items()}})


def localize_by_color(twin_or_cameras, color: str, *, height_m: float, cameras: Sequence[str] | None = None,
                      table_z: float = 0.0, square: bool = True,
                      expected_size_m: float | None = None) -> Localization:
    """Render (or take) RGB from each camera, segment ``color``, and localize the largest blob.

    ``twin_or_cameras`` is an So101Twin, or a mapping camera name -> (CameraModel, rgb).
    """
    views = []
    if hasattr(twin_or_cameras, "render"):
        twin = twin_or_cameras
        for name in cameras or twin.camera_names:
            masks = segment_color(twin.render(name), color)
            if masks:
                views.append((twin.camera(name), masks[0]))
    else:
        for name, (cam, rgb) in twin_or_cameras.items():
            if cameras and name not in cameras:
                continue
            masks = segment_color(rgb, color)
            if masks:
                views.append((cam, masks[0]))
    return localize(views, height_m=height_m, table_z=table_z, square=square, expected_size_m=expected_size_m)


def yaw_from_quat_wxyz(q) -> float:
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
