"""Segmenters: image + query -> object masks. Harness-neutral.

- ``ColorSegmenter``: HSV ranges for named colours; no model, no GPU. The query must contain a colour word.
- ``Sam3Segmenter``: open-vocabulary SAM3 over HTTP. It speaks the SAM3 service's wire format
  (POST /segment {image_base64, text_prompt} -> {results: [{mask_base64, shape, box, score, label}]},
  POST /segment_point {image_base64, point_coords}), so any server that implements it works, e.g. the one in
  ASPIRE (``python -m cap_harness.providers.sam3.service --port 8114``) or your own. Only the stdlib is used here.

``make_segmenter("color" | "sam3" | "auto")`` builds one from settings (env ``SO101_SEGMENTER``, ``SO101_SAM3_URL``).
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ..perception import COLOR_RANGES, DARK_COLORS, segment_color

DEFAULT_SAM3_URL = "http://127.0.0.1:8114"
COLOR_WORDS = tuple(COLOR_RANGES) + tuple(DARK_COLORS)


@dataclass
class Mask:
    mask: np.ndarray                 # (H, W) bool
    label: str
    score: float
    box_xyxy: tuple[float, float, float, float]

    @property
    def area_px(self) -> int:
        return int(self.mask.sum())

    @property
    def centroid_px(self) -> tuple[float, float]:
        vs, us = np.nonzero(self.mask)
        return float(us.mean()), float(vs.mean())

    def summary(self) -> dict:
        u, v = self.centroid_px
        return {"label": self.label, "score": round(self.score, 3), "centroid_px": [round(u, 1), round(v, 1)],
                "box_px": [int(b) for b in self.box_xyxy], "area_px": self.area_px}


def _box(mask: np.ndarray) -> tuple[float, float, float, float]:
    vs, us = np.nonzero(mask)
    return (float(us.min()), float(vs.min()), float(us.max()), float(vs.max())) if len(us) else (0.0, 0.0, 0.0, 0.0)


def without_robot(found: list[Mask], robot_px: np.ndarray | None, *, min_area: int = 40,
                  min_kept: float = 0.3) -> list[Mask]:
    """Masks with the robot's own pixels removed, largest first. A mask that was mostly robot (less than
    ``min_kept`` of it, or fewer than ``min_area`` pixels, left) is dropped: it was the robot, not an object.
    ``robot_px`` None (a backend that cannot tell) returns ``found`` unchanged."""
    if robot_px is None:
        return found
    out = []
    for m in found:
        keep = m.mask & ~robot_px
        n = int(keep.sum())
        if n >= min_area and n >= min_kept * m.area_px:
            out.append(Mask(keep, m.label, m.score, _box(keep)))
    return sorted(out, key=lambda m: -m.area_px)


@runtime_checkable
class Segmenter(Protocol):
    name: str

    def segment(self, rgb: np.ndarray, query: str) -> list[Mask]:
        """Masks of ``query`` in ``rgb``, best first; [] if none. Raise ValueError if the query cannot be served."""

    def segment_point(self, rgb: np.ndarray, u: float, v: float) -> list[Mask]:
        """Masks of whatever object is at pixel (u, v), best first."""


class ColorSegmenter:
    name = "color"

    def __init__(self, min_area: int = 40):
        self.min_area = min_area

    @staticmethod
    def color_in(query: str) -> str | None:
        words = query.lower().replace(",", " ").replace("-", " ").split()
        return next((w for w in words if w in COLOR_WORDS), None)

    def segment(self, rgb: np.ndarray, query: str) -> list[Mask]:
        color = self.color_in(query)
        if color is None:
            raise ValueError(f"colour segmentation needs a colour word {list(COLOR_WORDS)} in the query; got "
                             f"{query!r}. Use the SAM3 segmenter for open-vocabulary queries.")
        masks = segment_color(np.asarray(rgb), color, min_area=self.min_area)
        if not masks:
            return []
        biggest = float(masks[0].sum())
        return [Mask(m, query, float(m.sum()) / biggest, _box(m)) for m in masks]

    def segment_point(self, rgb: np.ndarray, u: float, v: float) -> list[Mask]:
        rgb = np.asarray(rgb)
        ui, vi = int(round(u)), int(round(v))
        out = []
        for color in COLOR_RANGES:
            for m in segment_color(rgb, color, min_area=self.min_area):
                if 0 <= vi < m.shape[0] and 0 <= ui < m.shape[1] and m[vi, ui]:
                    out.append(Mask(m, color, 1.0, _box(m)))
        return out


def _png_b64(rgb: np.ndarray) -> str:
    from PIL import Image

    arr = np.asarray(rgb)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(arr * 255.0)
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Sam3Segmenter:
    name = "sam3"

    def __init__(self, url: str | None = None, *, timeout_s: float = 120.0, max_results: int = 5):
        self.url = (url or os.environ.get("SO101_SAM3_URL") or os.environ.get("CAP_HARNESS_SAM3_URL")
                    or DEFAULT_SAM3_URL).rstrip("/")
        self.timeout_s, self.max_results = timeout_s, max_results

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise ValueError(f"SAM3 at {self.url}{path}: HTTP {e.code} {e.read()[:200]!r}") from e
        except (urllib.error.URLError, OSError) as e:
            raise ConnectionError(f"SAM3 service not reachable at {self.url} ({e}); start one or set "
                                  "SO101_SAM3_URL") from e

    def available(self) -> bool:
        try:
            urllib.request.urlopen(self.url + "/docs", timeout=2.0).close()
            return True
        except Exception:
            return False

    def segment(self, rgb: np.ndarray, query: str) -> list[Mask]:
        rgb = np.asarray(rgb)
        resp = self._post("/segment", {"image_base64": _png_b64(rgb), "text_prompt": query})
        out = []
        for item in resp.get("results", []):
            shape = tuple(int(s) for s in item["shape"])
            if shape != rgb.shape[:2]:
                raise ValueError(f"SAM3 mask shape {shape} != image {rgb.shape[:2]}")
            m = np.frombuffer(base64.b64decode(item["mask_base64"]), np.uint8).reshape(shape).astype(bool)
            if m.any():
                out.append(Mask(m, item.get("label") or query, float(item["score"]), tuple(item.get("box") or _box(m))))
        out.sort(key=lambda k: -k.score)
        return out[: self.max_results]

    def segment_point(self, rgb: np.ndarray, u: float, v: float) -> list[Mask]:
        rgb = np.asarray(rgb)
        resp = self._post("/segment_point", {"image_base64": _png_b64(rgb), "point_coords": [float(u), float(v)]})
        scores = resp.get("scores") or []
        if not scores:
            return []
        shape = tuple(int(s) for s in resp["masks_shape"])
        masks = np.frombuffer(base64.b64decode(resp["masks_base64"]), np.dtype(resp.get("masks_dtype", "float32")))
        masks = masks.reshape(shape) > 0
        out = [Mask(m, f"point({u:g}, {v:g})", float(s), _box(m)) for m, s in zip(masks, scores) if m.any()]
        out.sort(key=lambda k: -k.score)
        return out[: self.max_results]


class AutoSegmenter:
    """Colour when the query names a colour, SAM3 otherwise (if a SAM3 service answers)."""
    name = "auto"

    def __init__(self, sam3: Sam3Segmenter | None = None):
        self.color, self.sam3 = ColorSegmenter(), sam3 or Sam3Segmenter()

    def segment(self, rgb, query):
        if ColorSegmenter.color_in(query):
            return self.color.segment(rgb, query)
        return self.sam3.segment(rgb, query)

    def segment_point(self, rgb, u, v):
        try:
            return self.sam3.segment_point(rgb, u, v)
        except ConnectionError:
            return self.color.segment_point(rgb, u, v)


def make_segmenter(kind: str | None = None, **kw) -> Segmenter:
    kind = (kind or os.environ.get("SO101_SEGMENTER") or "color").lower()
    if kind == "color":
        return ColorSegmenter(**kw)
    if kind == "sam3":
        return Sam3Segmenter(**kw)
    if kind == "auto":
        return AutoSegmenter(Sam3Segmenter(**kw))
    raise ValueError(f"unknown segmenter {kind!r}: color | sam3 | auto")
