"""End-to-end RGB-only grasping in the twin: wrist scan -> Depth Anything 3 -> point cloud -> Contact-GraspNet ->
SO-101 move_tool targets, scored against the cube's true pose (run with .venv-vision/bin/python).

    .venv-vision/bin/python benchmarks/grasp_eval.py [--scenes 4] [--depth da3|true]
"""

from __future__ import annotations

import argparse
import math
import time

import mujoco
import numpy as np

from so101_adapter import depth as D
from so101_adapter.grasps import GraspNet, to_so101
from so101_adapter.kinematics import Pose5D
from so101_adapter.twin import So101Twin

SCAN = [(0.03, 0.0), (0.0, 0.03), (-0.03, 0.0), (0.0, -0.03), (0.0, 0.0)]     # hover offsets (m); centre last


def scan(twin: So101Twin, arm: str, xy, height: float = 0.10):
    """Undistorted wrist views from hover poses around xy, and the pixels in each that see the robot itself (the
    arm ends at the centre)."""
    views, masks, q = [], [], None
    for dx, dy in SCAN:
        r = twin.kinematics[arm].solve(Pose5D((xy[0] + dx, xy[1] + dy, height), 90.0, None), q_init=q, random_restarts=8)
        q = r.q
        twin.set_arm_joints(arm, q)
        mujoco.mj_forward(twin.model, twin.data)
        views.append(D.undistort(twin.camera(f"{arm}_wrist"), twin.render(f"{arm}_wrist")))
        masks.append(D.self_mask(twin.model, twin.data, views[-1]))
    return views, masks


def cloud(views, depths, xy, radius=0.12, masks=None):
    """Fused world points near xy; ``masks``: per-view pixels to drop (the robot itself)."""
    masks = masks or [None] * len(views)
    pts = np.concatenate([D.points(v, z, mask=None if m is None else ~m, stride=2)
                          for v, z, m in zip(views, depths, masks)])
    keep = (np.linalg.norm(pts[:, :2] - xy, axis=1) < radius) & (pts[:, 2] > -0.01) & (pts[:, 2] < 0.15)
    return pts[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=4)
    ap.add_argument("--depth", default="da3", choices=["da3", "true"])
    ap.add_argument("--model", default="depth-anything/DA3-BASE")
    ap.add_argument("--locate-noise-m", type=float, default=0.01)
    args = ap.parse_args()
    twin = So101Twin("pick_place")
    net = GraspNet()
    da3 = D.DA3(args.model) if args.depth == "da3" else None
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(args.scenes):
        twin.reset(seed=seed)
        cid = twin.model.body("cube").id
        cube = twin.data.xpos[cid].copy()
        half = float(twin.model.geom_size[[g for g in range(twin.model.ngeom) if twin.model.geom_bodyid[g] == cid][0]][0])
        R = twin.data.xmat[cid].reshape(3, 3)
        cube_yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        est = cube[:2] + rng.normal(0, args.locate_noise_m, 2)          # what an overhead locate() would give
        arm = "right" if est[0] > 0 else "left"
        views, masks = scan(twin, arm, est)
        t0 = time.time()
        if da3 is not None:
            depths = da3.posed(views)
            depths = [D.fit_table(v, z, "depth").apply(z) for v, z in zip(views, depths)]
        else:
            depths = []
            for k, v in enumerate(views):            # the scan left the arm at the centre: re-pose for each view
                r = twin.kinematics[arm].solve(Pose5D((est[0] + SCAN[k][0], est[1] + SCAN[k][1], 0.10), 90.0, None),
                                               random_restarts=8)
                twin.set_arm_joints(arm, r.q)
                mujoco.mj_forward(twin.model, twin.data)
                depths.append(D.raycast(twin.model, twin.data, v)[0])
        t_depth = time.time() - t0
        full = cloud(views, depths, est, masks=masks)
        seg = full[(full[:, 2] > 0.005) & (np.linalg.norm(full[:, :2] - est, axis=1) < 0.06)]
        t0 = time.time()
        G, S, C, W = net.predict(full, seg, views[-1].world_from_camera)
        t_grasp = time.time() - t0
        cands = to_so101(G, S, W, twin.kinematics)
        ok = [c for c in cands if c.arm]
        row = dict(seed=seed, cube=np.round(cube, 3).tolist(), n_grasps=len(cands), n_so101=len(ok),
                   depth_s=round(t_depth, 2), grasp_s=round(t_grasp, 2), pts=len(full), seg=len(seg))
        if ok:
            b = ok[0]
            p = np.asarray(b.position)
            yaw_err = abs(((b.yaw_deg - cube_yaw) + 45) % 90 - 45)        # cube faces repeat every 90 deg
            row.update(best=b.as_dict(), centre_err_mm=round(float(np.linalg.norm(p[:2] - cube[:2]) * 1000), 1),
                       height_err_mm=round(float((p[2] - cube[2]) * 1000), 1), yaw_err_deg=round(yaw_err, 1),
                       fits=bool(b.width_m > 2 * half - 0.004))
        rows.append(row)
        print(row, flush=True)
    good = [r for r in rows if r.get("best")]
    if good:
        print(f"\n{args.depth}: SO-101 grasp found in {len(good)}/{len(rows)} scenes | centre err median "
              f"{np.median([r['centre_err_mm'] for r in good]):.1f} mm | height err median "
              f"{np.median([abs(r['height_err_mm']) for r in good]):.1f} mm | yaw err median "
              f"{np.median([r['yaw_err_deg'] for r in good]):.1f} deg | graspnet {np.mean([r['grasp_s'] for r in rows]):.1f} s")


if __name__ == "__main__":
    main()
