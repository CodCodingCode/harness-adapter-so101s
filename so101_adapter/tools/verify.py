"""Check a run's result independently of the model that ran it.

A run ends when the model says it is done. That is a claim, not a result: agents claim success that did not happen
(RoboARCade measured 24-39 %). This module grades the run from the robot's own sensors and keeps that verdict apart
from the model's claim, so success rates compared across harnesses and models mean the same thing.

Checks (each is "measured": no model call):

* ``scene_changed``  overhead image before vs after, inside the boxes of the objects the task names (or the whole
  image): did anything move at all? (can fail a run, never pass one)
* ``object_moved``   per colour the task names: blob centroid before -> after, projected to the table (cm moved;
  evidence only)
* ``placed``         "put/place the <colour> ... in/on the <colour> ...": object centre within ``place_tol_m`` of the
  target's centre (both seen by the overhead camera)
* ``holding``        "pick up / lift / hold the ...": a gripper's measured jaw gap vs the object's width before the run
  (closed on nothing, or open wider than the object, is not holding)

A check that cannot be made (object hidden by an arm, colour not in the task) is reported with ok=None, never
guessed. ``verdict`` combines them: any measured failure -> "fail"; at least one measured pass and none failing ->
"pass"; otherwise "unknown". A harness may add other evidence (its done() gate, a model judge) as extra checks with
kind "gate" / "model"; those are recorded but only decide the verdict when no measured check could.

Harness-neutral: the verifier sees only images, camera models and gripper gaps, through plain callables.

    v = Verifier(frames=lambda: {"overhead": rgb}, camera=robot.camera, gaps=lambda: {"left": 0.021})
    v.snapshot()                       # at the start of the run
    ...
    report = v.verify(task, claim={"success": True, "summary": "..."})
    report["verdict"]                  # "pass" | "fail" | "unknown"
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..perception import COLOR_RANGES, DARK_COLORS, segment_color

COLORS = tuple(COLOR_RANGES) + ("grey", "gray", "black")
OBJECT_Z_M = 0.015          # project object and target at the same height so camera bias mostly cancels
MOVED_M = 0.01              # an object "moved" if its centre shifted more than this (overhead is good to ~1 cm)
PLACE_TOL_M = 0.055         # half a 10 cm box plus the overhead camera's error
PIXEL_DIFF = 30             # grey-level change that counts as a changed pixel
CHANGED_FRAC = 0.02         # fraction of a region's pixels that must change for "the scene changed"
EMPTY_GAP_M = 0.003         # a gripper closed to under this holds nothing
PLACE_RE = re.compile(r"\b(?:put|place|move|drop|transfer|stack)\s+(?:the\s+)?(.+?)\s+"
                      r"(?:in|into|inside|on|onto|on top of)\s+(?:the\s+)?(.+?)\s*\.?\s*$", re.I)
HOLD_RE = re.compile(r"\b(pick\s+up|lift|hold|grab|grasp|raise)\b", re.I)
MANIP_RE = re.compile(r"\b(put|place|move|drop|transfer|stack|push|slide|pick|lift|hold|grab|grasp|raise|flip|"
                      r"open|close|fold|pour|throw|hand)\b", re.I)


def colors_in(text: str) -> list[str]:
    """Colour words in ``text``, in order (grey and gray count once)."""
    words = re.findall(r"[a-z]+", text.lower())
    out = []
    for w in words:
        w = "grey" if w == "gray" else w
        if w in COLORS and w not in out:
            out.append(w)
    return out


def image_change(before: np.ndarray, after: np.ndarray, box=None) -> dict:
    """Fraction of pixels (inside ``box`` = [u0, v0, u1, v1], else the whole image) whose grey level changed by more
    than PIXEL_DIFF, and the mean absolute change. Images must be the same size."""
    a = np.asarray(before, float)[..., :3].mean(-1)
    b = np.asarray(after, float)[..., :3].mean(-1)
    if a.shape != b.shape:
        raise ValueError(f"image sizes differ: {a.shape} vs {b.shape}")
    if box is not None:
        u0, v0, u1, v1 = (int(round(x)) for x in box)
        a, b = a[max(v0, 0):v1, max(u0, 0):u1], b[max(v0, 0):v1, max(u0, 0):u1]
    d = np.abs(a - b)
    return {"changed_frac": round(float((d > PIXEL_DIFF).mean()) if d.size else 0.0, 4),
            "mean_abs": round(float(d.mean()) if d.size else 0.0, 2)}


@dataclass
class Blob:
    color: str
    centroid_px: tuple[float, float]
    box_px: tuple[int, int, int, int]
    area_px: int
    xy_m: tuple[float, float] | None = None       # centre on the plane z = OBJECT_Z_M
    width_m: float | None = None                  # the shorter side of its footprint on that plane


def find_blob(rgb: np.ndarray, color: str, camera=None) -> Blob | None:
    """The largest blob of ``color``; with a camera model, its centre and short side on the table plane."""
    try:
        masks = segment_color(rgb, "grey" if color == "gray" else color)
    except ValueError:
        return None
    if not masks:
        return None
    m = masks[0]
    vs, us = np.nonzero(m)
    blob = Blob(color, (float(us.mean()), float(vs.mean())), (int(us.min()), int(vs.min()), int(us.max()) + 1,
                                                              int(vs.max()) + 1), int(m.sum()))
    if camera is not None:
        try:
            pts = camera.pixels_to_plane(np.column_stack([us, vs])[:: max(1, len(us) // 400)], OBJECT_Z_M)
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            c = camera.pixels_to_plane([blob.centroid_px], OBJECT_Z_M)[0]
            if np.all(np.isfinite(c)):
                blob.xy_m = (float(c[0]), float(c[1]))
            if len(pts) >= 3:
                xy = pts[:, :2] - pts[:, :2].mean(0)
                ev = np.linalg.eigh(np.cov(xy.T))[1]               # footprint axes
                ext = (xy @ ev).max(0) - (xy @ ev).min(0)
                blob.width_m = float(ext.min())
        except Exception:                                          # a camera that cannot project: pixels only
            pass
    return blob


def _check(name: str, ok, evidence: str, kind: str = "measured", **data) -> dict:
    return {"name": name, "kind": kind, "ok": ok, "evidence": evidence, **({"data": data} if data else {})}


@dataclass
class Verifier:
    """``frames()`` -> {camera: RGB}; ``camera(name)`` -> a perception.CameraModel (or None: pixels only);
    ``gaps()`` -> {arm: measured jaw gap in m} (optional)."""
    frames: Callable[[], dict]
    camera: Callable[[str], object] | None = None
    gaps: Callable[[], dict] | None = None
    view: str = "overhead"
    before: dict = field(default_factory=dict)
    before_t: float | None = None

    def snapshot(self) -> dict:
        """Remember the scene at the start of the run (call before the first motion)."""
        self.before = {k: np.asarray(v).copy() for k, v in (self.frames() or {}).items()}
        self.before_t = time.time()
        return self.before

    def _cam(self):
        if self.camera is None:
            return None
        try:
            return self.camera(self.view)
        except Exception:
            return None

    def verify(self, task: str, claim: dict | None = None, extra: list[dict] | None = None) -> dict:
        """Grade the run now. ``claim``: what the model said ({"success", "summary"}); recorded beside the verdict,
        never used for it. ``extra``: more checks (kind "gate" / "model") from the harness."""
        checks: list[dict] = []
        after = {k: np.asarray(v) for k, v in (self.frames() or {}).items()}
        b, a = self.before.get(self.view), after.get(self.view)
        cam = self._cam()
        colors = colors_in(task)
        manip = bool(MANIP_RE.search(task))
        if b is None or a is None:
            checks.append(_check("scene_changed", None, f"no {self.view} image "
                                 f"{'from the start of the run' if b is None else 'now'}"))
        else:
            blobs_b = {c: find_blob(b, c, cam) for c in colors}
            blobs_a = {c: find_blob(a, c, cam) for c in colors}
            pm = PLACE_RE.search(task.strip())
            moved_c = (colors_in(pm.group(1)) if pm else colors) or colors     # the object, not the target
            boxes = [x.box_px for c in moved_c for x in (blobs_b.get(c), blobs_a.get(c)) if x is not None]
            if boxes:
                box = (min(x[0] for x in boxes) - 10, min(x[1] for x in boxes) - 10,
                       max(x[2] for x in boxes) + 10, max(x[3] for x in boxes) + 10)
                ch = image_change(b, a, box)
                where = f"around the {', '.join(moved_c)} object (pixels {list(box)})"
            else:
                ch, where = image_change(b, a), "over the whole image"
            changed = ch["changed_frac"] >= CHANGED_FRAC
            # a change is necessary, not sufficient: this check can fail a run but never pass one
            checks.append(_check("scene_changed", False if (manip and not changed) else None,
                                 f"{ch['changed_frac'] * 100:.1f}% of pixels changed {where}"
                                 + ("" if manip else " (task names no manipulation: not graded)")
                                 + (": nothing the task names moved" if manip and not changed else ""), **ch))
            for c in colors:
                x0, x1 = blobs_b[c], blobs_a[c]
                if x0 is None or x1 is None:
                    checks.append(_check(f"object_moved:{c}", None, f"{c} not seen in the {self.view} image "
                                         f"{'at the start' if x0 is None else 'now (hidden by an arm, held, or gone)'}"))
                    continue
                if x0.xy_m and x1.xy_m:
                    d = float(np.hypot(x1.xy_m[0] - x0.xy_m[0], x1.xy_m[1] - x0.xy_m[1]))
                    checks.append(_check(f"object_moved:{c}", None,
                                         f"{c}: ({x0.xy_m[0]:.3f}, {x0.xy_m[1]:.3f}) -> ({x1.xy_m[0]:.3f}, "
                                         f"{x1.xy_m[1]:.3f}) m, {d * 100:.1f} cm", moved_m=round(d, 4),
                                         before_xy=x0.xy_m, after_xy=x1.xy_m))
                else:
                    dp = float(np.hypot(x1.centroid_px[0] - x0.centroid_px[0], x1.centroid_px[1] - x0.centroid_px[1]))
                    checks.append(_check(f"object_moved:{c}", None, f"{c}: centroid moved {dp:.0f} px",
                                         moved_px=round(dp, 1)))
            checks += self._placed(task, blobs_a, blobs_b)
            checks += self._holding(task, colors, blobs_b, blobs_a)
        checks += list(extra or [])
        return {"task": task, "verdict": combine(checks), "claim": claim or {}, "checks": checks,
                "t_start": self.before_t, "t_end": time.time()}

    def _placed(self, task: str, after: dict, before: dict) -> list[dict]:
        m = PLACE_RE.search(task.strip())
        if not m:
            return []
        obj_c, tgt_c = colors_in(m.group(1)), colors_in(m.group(2))
        if not obj_c or not tgt_c:
            return [_check("placed", None, "place task, but the object or the target has no colour to find it by")]
        o, t = after.get(obj_c[0]), after.get(tgt_c[0]) or before.get(tgt_c[0])
        if o is None:
            return [_check("placed", None, f"{obj_c[0]} object not visible now (inside a walled target, held, or "
                                            f"hidden by an arm)")]
        if t is None or not (o.xy_m and t.xy_m):
            return [_check("placed", None, f"{tgt_c[0]} target not located")]
        dx, dy = o.xy_m[0] - t.xy_m[0], o.xy_m[1] - t.xy_m[1]
        ok = max(abs(dx), abs(dy)) <= PLACE_TOL_M
        return [_check("placed", ok, f"{obj_c[0]} centre {np.hypot(dx, dy) * 100:.1f} cm from the {tgt_c[0]} centre "
                                     f"(limit {PLACE_TOL_M * 100:.1f} cm per axis)", dx_m=round(dx, 4),
                       dy_m=round(dy, 4))]

    def _holding(self, task: str, colors: list[str], before: dict, after: dict) -> list[dict]:
        if not HOLD_RE.search(task) or PLACE_RE.search(task.strip()) or self.gaps is None:
            return []
        try:
            gaps = {k: float(v) for k, v in (self.gaps() or {}).items() if v is not None}
        except Exception as exc:
            return [_check("holding", None, f"gripper gaps unavailable ({type(exc).__name__}: {exc})")]
        if not gaps:
            return [_check("holding", None, "no measured gripper gap")]
        obj = before.get(colors[0]) if colors else None
        width = obj.width_m if obj else None
        txt = ", ".join(f"{k} {v * 1000:.1f} mm" for k, v in gaps.items())
        if all(g < EMPTY_GAP_M for g in gaps.values()):
            return [_check("holding", False, f"every gripper closed to under {EMPTY_GAP_M * 1000:.0f} mm ({txt}): "
                                             f"holding nothing", gaps_m=gaps)]
        if width is None:
            return [_check("holding", None, f"jaw gaps {txt}; object width unknown", gaps_m=gaps)]
        # Fin-Ray blades wrap the object, so a held object reads somewhat narrower than it is, never much wider
        fits = {k: 0.3 * width <= g <= width + 0.01 for k, g in gaps.items()}
        ok = any(fits.values())
        if ok and colors and after.get(colors[0]) is not None and before.get(colors[0]) is not None:
            a0, a1 = before[colors[0]], after[colors[0]]
            if a0.xy_m and a1.xy_m and np.hypot(a1.xy_m[0] - a0.xy_m[0], a1.xy_m[1] - a0.xy_m[1]) < MOVED_M:
                return [_check("holding", False, f"jaw gaps {txt} fit the {width * 1000:.0f} mm object, but it is "
                                                 f"still where it started", gaps_m=gaps, width_m=width)]
        return [_check("holding", ok, f"jaw gaps {txt} vs the object's {width * 1000:.0f} mm width "
                                      f"({'consistent with holding it' if ok else 'not consistent with holding it'})",
                       gaps_m=gaps, width_m=round(width, 4))]


def combine(checks: list[dict]) -> str:
    measured = [c["ok"] for c in checks if c.get("kind") == "measured" and c.get("ok") is not None]
    if any(v is False for v in measured):
        return "fail"
    if measured:
        return "pass"
    other = [c["ok"] for c in checks if c.get("ok") is not None]
    if any(v is False for v in other):
        return "fail"
    return "pass" if other else "unknown"


def write_report(report: dict, log_dir: Path, before: np.ndarray | None = None, after: np.ndarray | None = None) -> Path:
    """<log_dir>/verify.json, plus verify_before.jpg / verify_after.jpg when the images are given."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    out = log_dir / "verify.json"
    out.write_text(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    try:
        from PIL import Image

        for name, img in (("verify_before.jpg", before), ("verify_after.jpg", after)):
            if img is not None:
                Image.fromarray(np.asarray(img, np.uint8)).save(log_dir / name, quality=85)
    except Exception:
        pass
    return out


__all__ = ["Verifier", "image_change", "find_blob", "colors_in", "combine", "write_report"]
