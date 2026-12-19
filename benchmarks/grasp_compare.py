"""Compare grasp sources on the twin cube: {true depth, Depth Anything 3} x {Contact-GraspNet, geometric top-down}.
Run with .venv-vision/bin/python benchmarks/grasp_compare.py [--scenes 6]."""

from __future__ import annotations

import argparse
import math
import sys

import mujoco
import numpy as np

sys.path.insert(0, "benchmarks")
import grasp_eval as GE  # noqa: E402

from so101_adapter import depth as D  # noqa: E402
from so101_adapter.grasps import GraspNet, to_so101, top_down  # noqa: E402
from so101_adapter.kinematics import Pose5D  # noqa: E402
from so101_adapter.perception import segment_color  # noqa: E402
from so101_adapter.twin import So101Twin  # noqa: E402


def largest(view, color):
    ms = segment_color(view.rgb, color)
    return ms[0] if ms else np.zeros(view.rgb.shape[:2], bool)


def score(g, cube, cube_yaw, half):
    p = np.asarray(g.position)
    return dict(centre_mm=float(np.linalg.norm(p[:2] - cube[:2]) * 1000), z_mm=float((p[2] - cube[2]) * 1000),
                yaw_deg=float(abs(((g.yaw_deg - cube_yaw) + 45) % 90 - 45)), width_mm=float(g.width_m * 1000),
                pitch=float(g.pitch_deg),
                # would it close on the cube? centre within half a side, jaws within 20 deg of a face, opening ok
                good=bool(np.linalg.norm(p[:2] - cube[:2]) < half and abs(((g.yaw_deg - cube_yaw) + 45) % 90 - 45) < 20
                          and abs(p[2] - cube[2]) < half and g.pitch_deg > 50))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=6)
    ap.add_argument("--model", default="depth-anything/DA3-BASE")
    args = ap.parse_args()
    twin = So101Twin("pick_place")
    net, da3 = GraspNet(), D.DA3(args.model)
    rng = np.random.default_rng(0)
    res = {k: [] for k in ("true+graspnet", "true+topdown", "da3+graspnet", "da3+topdown")}
    for seed in range(args.scenes):
        twin.reset(seed=seed)
        cid = twin.model.body("cube").id
        cube = twin.data.xpos[cid].copy()
        R = twin.data.xmat[cid].reshape(3, 3)
        cyaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        half = 0.016
        est = cube[:2] + rng.normal(0, 0.01, 2)
        arm = "right" if est[0] > 0 else "left"
        views, masks = GE.scan(twin, arm, est)
        true = []
        for k, v in enumerate(views):
            r = twin.kinematics[arm].solve(Pose5D((est[0] + GE.SCAN[k][0], est[1] + GE.SCAN[k][1], 0.10), 90.0, None),
                                           random_restarts=8)
            twin.set_arm_joints(arm, r.q)
            mujoco.mj_forward(twin.model, twin.data)
            true.append(D.raycast(twin.model, twin.data, v)[0])
        pred = da3.posed(views)
        pred = [D.fit_table(v, z, "depth", exclude=m).apply(z) for v, z, m in zip(views, pred, masks)]
        for src, depths in (("true", true), ("da3", pred)):
            full = GE.cloud(views, depths, est, masks=masks)
            # object points from the object's pixels in each view (here its colour), not from a height threshold
            seg = np.concatenate([D.points(v, z, mask=obj & ~m, stride=1) for v, z, m, obj in
                                  zip(views, depths, masks, [largest(v, "red") for v in views])])
            seg = seg[np.linalg.norm(seg[:, :2] - est, axis=1) < 0.06]
            G, S, C, W = net.predict(full, seg, twin.camera("overhead").world_from_camera)
            ok = [g for g in to_so101(G, S, W, twin.kinematics) if g.arm]
            res[f"{src}+graspnet"].append(score(ok[0], cube, cyaw, half) if ok else None)
            td = top_down(seg)
            res[f"{src}+topdown"].append(score(td, cube, cyaw, half) if td else None)
        print(f"seed {seed}: " + " | ".join(f"{k}: {'none' if v[-1] is None else ('GOOD' if v[-1]['good'] else 'bad') + ' %.0fmm %.0fdeg' % (v[-1]['centre_mm'], v[-1]['yaw_deg'])}"
                                        for k, v in res.items()), flush=True)
    print()
    for k, v in res.items():
        got = [r for r in v if r]
        if not got:
            print(f"{k:14s}: no grasps"); continue
        print(f"{k:14s}: would grasp {sum(r['good'] for r in got)}/{len(v)} | centre {np.median([r['centre_mm'] for r in got]):5.1f} mm | "
              f"height {np.median([abs(r['z_mm']) for r in got]):4.1f} mm | jaw yaw {np.median([r['yaw_deg'] for r in got]):4.1f} deg | "
              f"pitch {np.median([r['pitch'] for r in got]):3.0f}")


if __name__ == "__main__":
    main()
