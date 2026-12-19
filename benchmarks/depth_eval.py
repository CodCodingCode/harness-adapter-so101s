"""Measure RGB-only depth against the twin's true depth (run with .venv-vision/bin/python).

For each scene the twin renders the calibrated cameras (real lens distortion), true depth comes from casting a ray
through every undistorted pixel, and each method's depth is compared in millimetres: on the table, on the cube
(3D point error) and as the cube's top height above the table.

    .venv-vision/bin/python benchmarks/depth_eval.py [--scenes 4] [--methods da3-base-posed,da2-small ...]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from so101_adapter import depth as D
from so101_adapter.kinematics import Pose5D
from so101_adapter.twin import So101Twin

CAMS = ("overhead", "left_wrist", "right_wrist")
VISIBLE_GROUPS = np.array([1, 1, 1, 0, 0, 0], np.uint8)


def true_depth(twin: So101Twin, view: D.View, stride: int = 2):
    """Camera-z depth (H, W) and geom id (H, W) from ray casting through the undistorted pixels."""
    m, d = twin.model, twin.data
    pix, shape = D.pixel_grid(view.size, stride)
    origin, dirs = view.rays(pix)
    start = origin + dirs[0] * 0.0                      # same origin for all rays
    off = 0.005                                         # skip the lens housing right at the camera
    geomid = np.zeros(len(dirs), np.int32)
    dist = np.zeros(len(dirs), np.float64)
    pnt = np.ascontiguousarray(start + dirs.mean(0) * 0)
    # mj_multiRay casts all rays from one point; start 5 mm out along each ray by moving the point per ray instead
    for i in range(0, len(dirs), 20000):
        sl = slice(i, i + 20000)
        n = len(dirs[sl])
        gid = np.zeros(n, np.int32)
        dst = np.zeros(n, np.float64)
        mujoco.mj_multiRay(m, d, pnt, np.ascontiguousarray(dirs[sl]).ravel(), VISIBLE_GROUPS, 1, -1, gid, dst, None,
                           n, 5.0)
        geomid[sl], dist[sl] = gid, dst
    near = (dist >= 0) & (dist < off)                   # re-cast the few rays that hit the lens housing
    for k in np.flatnonzero(near):
        p = pnt + dirs[k] * off
        g = np.zeros(1, np.int32)
        dk = mujoco.mj_ray(m, d, p, dirs[k], VISIBLE_GROUPS, 1, -1, g)
        dist[k], geomid[k] = (dk + off, g[0]) if dk >= 0 else (-1, -1)
    z = np.where(dist > 0, dist * (dirs @ view.forward), np.nan)
    full_z = np.full((view.size[1], view.size[0]), np.nan, np.float32)
    full_g = np.full((view.size[1], view.size[0]), -1, np.int32)
    u, v = pix[:, 0].astype(int), pix[:, 1].astype(int)
    full_z[v, u], full_g[v, u] = z, geomid
    return full_z, full_g, (u, v)


def scene(twin: So101Twin, seed: int, hover: bool):
    twin.reset(seed=seed)
    cube = twin.data.xpos[twin.model.body("cube").id].copy()
    if hover:                                           # right wrist camera ~10 cm above the cube, fingers down
        res = twin.kinematics["right"].solve(Pose5D((cube[0], cube[1], cube[2] + 0.10), 90.0, None), random_restarts=8)
        twin.set_arm_joints("right", res.q)
    mujoco.mj_forward(twin.model, twin.data)
    return cube


def evaluate(view, z_pred, z_true, gid, uv, cube_geoms, table_geom):
    u, v = uv
    zt, zp, g = z_true[v, u], z_pred[v, u], gid[v, u]
    ok = np.isfinite(zt) & np.isfinite(zp) & (zt < 1.5)
    out = {}
    tab = ok & (g == table_geom)
    out["table_mm"] = float(np.median(np.abs(zp[tab] - zt[tab])) * 1000) if tab.any() else None
    cub = ok & np.isin(g, cube_geoms)
    if cub.sum() >= 10:
        pix = np.column_stack([u[cub], v[cub]]).astype(float)
        o, dirs = view.rays(pix)
        c = dirs @ view.forward
        pt = o + dirs * (zt[cub] / c)[:, None]
        pp = o + dirs * (zp[cub] / c)[:, None]
        out["cube_px"] = int(cub.sum())
        out["cube_3d_mm"] = float(np.median(np.linalg.norm(pp - pt, axis=1)) * 1000)
        out["cube_top_mm"] = float((np.percentile(pp[:, 2], 90) - np.percentile(pt[:, 2], 90)) * 1000)
    out["absrel"] = float(np.median(np.abs(zp[ok] - zt[ok]) / zt[ok]))
    return out


METHODS = {
    # name: (loader key, how)
    "da2-metric-small+fit": ("da2:depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", "single+fit"),
    "da3-base+fit": ("da3:depth-anything/DA3-BASE", "single+fit"),
    "da3-metric-large": ("da3:depth-anything/DA3METRIC-LARGE", "single"),
    "da3-metric-large+fit": ("da3:depth-anything/DA3METRIC-LARGE", "single+fit"),
    "da3-base-posed": ("da3:depth-anything/DA3-BASE", "posed"),
    "da3-base-posed+fit": ("da3:depth-anything/DA3-BASE", "posed+fit"),
    "da3-large-posed": ("da3:depth-anything/DA3-LARGE-1.1", "posed"),
    "da3-large-posed+fit": ("da3:depth-anything/DA3-LARGE-1.1", "posed+fit"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=4)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default="runs/depth_eval")
    args = ap.parse_args()
    methods = [m for m in args.methods.split(",") if m]
    twin = So101Twin("pick_place")
    cube_geoms = [g for g in range(twin.model.ngeom) if twin.model.geom_bodyid[g] == twin.model.body("cube").id]
    table_geom = twin.model.geom("table").id
    cases = [(s, False, "overhead") for s in range(args.scenes)] + [(s, True, "right_wrist") for s in range(args.scenes)]
    # render every case once
    data = []
    for seed, hover, cam in cases:
        cube = scene(twin, seed, hover)
        views = [D.undistort(twin.camera(c), twin.render(c)) for c in CAMS]
        target = views[CAMS.index(cam)]
        zt, gid, uv = true_depth(twin, target)
        data.append(dict(seed=seed, hover=hover, cam=cam, views=views, target=CAMS.index(cam), zt=zt, gid=gid, uv=uv,
                         cube=cube))
    loaded, results = {}, {}
    for name in methods:
        key, how = METHODS[name]
        kind, mid = key.split(":", 1)
        if key not in loaded:
            loaded.clear()                               # one model in memory at a time
            t0 = time.time()
            loaded[key] = D.DA3(mid) if kind == "da3" else D.DA2(mid)
            print(f"loaded {mid} in {time.time() - t0:.0f}s", flush=True)
        model = loaded[key]
        rows = []
        for case in data:
            view = case["views"][case["target"]]
            t0 = time.time()
            if how.startswith("posed"):
                z = model.posed(case["views"])[case["target"]]
            else:
                z = model.single(view)
            dt = time.time() - t0
            fit = None
            if how.endswith("+fit"):
                fkind = getattr(model, "kind", "depth")
                fit = D.fit_table(view, z, fkind)
                z = fit.apply(z)
            r = evaluate(view, z, case["zt"], case["gid"], case["uv"], cube_geoms, table_geom)
            r.update(seed=case["seed"], cam=case["cam"], hover=case["hover"], ms=round(dt * 1000),
                     fit_rms_mm=None if fit is None else round(fit.rms_m * 1000, 2))
            rows.append(r)
        results[name] = rows
        for cam in ("overhead", "right_wrist"):
            rs = [r for r in rows if r["cam"] == cam]
            med = lambda k: np.nanmedian([abs(r[k]) for r in rs if r.get(k) is not None]) if any(r.get(k) is not None for r in rs) else float("nan")
            print(f"{name:24s} {cam:11s}: table {med('table_mm'):6.1f} mm | cube 3D {med('cube_3d_mm'):6.1f} mm | "
                  f"cube top {med('cube_top_mm'):6.1f} mm | absrel {med('absrel'):.3f} | {np.mean([r['ms'] for r in rs]):.0f} ms",
                  flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    # save one overhead and one wrist case for viewing
    import cv2
    for case in (data[0], data[args.scenes]):
        v = case["views"][case["target"]]
        cv2.imwrite(str(out / f"{case['cam']}_seed{case['seed']}_rgb.png"), cv2.cvtColor(v.rgb, cv2.COLOR_RGB2BGR))
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
