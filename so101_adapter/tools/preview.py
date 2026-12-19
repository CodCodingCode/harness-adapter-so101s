"""Draw a planned gripper pose on a camera image ("ghost gripper"), so a model sees where a move would put the hand
before anything moves.

Harness-neutral: it takes the hand's convex pieces as world points (from whatever gripper model is active, e.g. the
STL hulls of a custom gripper), a camera model with ``project(points) -> (uv, in_front)``, and an RGB image.

    over, zoom = draw_ghost(rgb, camera, planned_pieces, current=current_pieces, path=tool_path, target=xyz)
"""

from __future__ import annotations

import cv2
import numpy as np

PLANNED = (0, 230, 255)        # cyan: where the hand would be
CURRENT = (255, 170, 0)        # orange: where it is now
PATH = (255, 255, 255)
TARGET = (255, 40, 40)


def _polys(camera, pieces) -> list[np.ndarray]:
    out = []
    for p in pieces or []:
        p = np.asarray(p, float).reshape(-1, 3)
        if len(p) < 3:
            continue
        uv, front = camera.project(p)
        uv = uv[front & np.all(np.isfinite(uv), axis=1)]
        if len(uv) >= 3:
            out.append(cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2))
    return out


def draw_ghost(rgb: np.ndarray, camera, planned, *, current=None, path=None, target=None,
               zoom_px: int = 110, zoom_scale: int = 3) -> tuple[np.ndarray, np.ndarray | None]:
    """The image with the planned hand filled (translucent cyan, outlined), the current hand outlined in orange, the
    tool path as a white line and the target as a red cross. Also a zoomed crop (``zoom_scale`` x) around the planned
    hand, where millimetres show; None if the hand is off-image."""
    img = np.ascontiguousarray(np.asarray(rgb, np.uint8)[..., :3]).copy()
    h, w = img.shape[:2]
    planned_polys = _polys(camera, planned)
    fill = img.copy()
    for poly in planned_polys:
        cv2.fillPoly(fill, [np.round(poly).astype(np.int32)], PLANNED)
    img = cv2.addWeighted(fill, 0.35, img, 0.65, 0)
    for poly in planned_polys:
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, PLANNED, 1, cv2.LINE_AA)
    for poly in _polys(camera, current):
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, CURRENT, 1, cv2.LINE_AA)
    if path is not None and len(path) >= 2:
        uv, front = camera.project(np.asarray(path, float))
        uv = uv[front]
        if len(uv) >= 2:
            cv2.polylines(img, [np.round(uv).astype(np.int32)], False, PATH, 1, cv2.LINE_AA)
    if target is not None:
        uv, front = camera.project(np.asarray(target, float).reshape(1, 3))
        if front[0] and np.all(np.isfinite(uv[0])):
            u, v = np.round(uv[0]).astype(int)
            cv2.drawMarker(img, (int(u), int(v)), TARGET, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    zoom = None
    if planned_polys:
        pts = np.concatenate(planned_polys)
        cu, cv_ = np.clip(pts.mean(0), 0, [w - 1, h - 1]).astype(int)
        if pts[:, 0].max() >= 0 and pts[:, 0].min() < w and pts[:, 1].max() >= 0 and pts[:, 1].min() < h:
            u0, v0 = max(0, cu - zoom_px), max(0, cv_ - zoom_px)
            u1, v1 = min(w, cu + zoom_px), min(h, cv_ + zoom_px)
            crop = img[v0:v1, u0:u1]
            if crop.size:
                zoom = cv2.resize(crop, (crop.shape[1] * zoom_scale, crop.shape[0] * zoom_scale),
                                  interpolation=cv2.INTER_CUBIC)
    return img, zoom


__all__ = ["draw_ghost"]
