"""Export the Fin-Ray gripper (now on both real arms, 2026-12-02) as collision hulls for the station model.

Source: the sim repo's registered Fin-Ray model (robots/so101/sim/pi_sim_so101, PI_SIM_FINRAY=rigid), whose jaw bodies
use the same frames as the station's rig_geometry.json (Menagerie SO-101). Writes
so101_adapter/realrun/finray_geometry.json, used by so101_adapter.realrun.finray:

  fixed / moving   convex hulls in the gripper / moving-jaw body frames: each jaw's 24 CoACD pieces merged into a few
                   hulls (a little larger than the pieces, never smaller), and one hull per TPU blade
  tcp_in_gripper   the tool point: between the closed blades, 4.8 mm back from their ends (the same set-back as the
                   person-confirmed stock tool point from the stock fingertips)
  gap_spheres      two 0.8 mm spheres on the blades' inner faces at the tool point, for the jaw-gap table
  closed_rad       the gripper angle where the blades' knurled faces meet (pi_sim's FINRAY_CLOSED_RAD)

The meshes are from "SO101 Robot Arm Fin-Ray Gripper" by GauravMM (MakerWorld Exclusive License): hulls derived for
our own use only, do not publish.

    .venv-vision/bin/python scripts/build_finray_geometry.py [--jaw-hulls 7]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PI_SIM = Path(__file__).resolve().parents[3] / "so101" / "sim" / "pi_sim_so101"
OUT = Path(__file__).resolve().parents[1] / "so101_adapter" / "realrun" / "finray_geometry.json"
TCP_SETBACK_M = 0.0048            # stock: tool point -99.6 mm vs fingertip end -104.4 mm along the fingers
SPHERE_R = 0.0008


def _local(m, g):
    """Vertices of mesh geom g in its body's frame."""
    import mujoco

    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return v @ R.reshape(3, 3).T + m.geom_pos[g]


def _hull(points: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull

    return points[ConvexHull(points).vertices]


def _volume(points: np.ndarray) -> float:
    from scipy.spatial import ConvexHull

    return float(ConvexHull(points).volume)


def _merge(pieces: list[np.ndarray], k: int, seed: int = 0) -> list[np.ndarray]:
    """k hulls covering all pieces: k-means on piece centroids (along the jaw), each cluster hulled."""
    c = np.array([p.mean(0) for p in pieces])
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(20):
        cent = c[rng.choice(len(c), k, replace=False)]
        for _ in range(50):
            lab = np.argmin(((c[:, None] - cent[None]) ** 2).sum(-1), 1)
            cent = np.array([c[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
        hulls = [np.concatenate([pieces[i] for i in np.flatnonzero(lab == j)]) for j in range(k) if (lab == j).any()]
        vol = sum(_volume(h) for h in hulls)
        if best is None or vol < best[0]:
            best = (vol, hulls)
    return [_hull(h) for h in best[1]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jaw-hulls", type=int, default=7)
    args = ap.parse_args()
    os.environ["PI_SIM_GRIPPER"], os.environ["PI_SIM_FINRAY"] = "finray", "rigid"
    sys.path.insert(0, str(PI_SIM))
    import mujoco
    from pi_sim import scene

    m = scene.build_model()
    d = mujoco.MjData(m)
    side = "right"                                   # both arms are the same part; frames are per body
    gb, mb = m.body(f"{side}_gripper").id, m.body(f"{side}_moving_jaw_so101_v1").id
    ja = m.joint(f"{side}_gripper").id
    closed = float(m.jnt_range[ja][0])

    parts = {"fixed": {"jaw": [], "blade_a": [], "blade_b": []}, "moving": {"jaw": [], "blade_a": [], "blade_b": []}}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in (gb, mb) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        name = m.mesh(m.geom_dataid[g]).name
        jaw = "fixed" if b == gb else "moving"
        if f"coacd_{jaw}_jaw" in name:
            parts[jaw]["jaw"].append(_local(m, g))
        for blade in ("a", "b"):
            if f"finray_{jaw}_blade_{blade}_" in name:
                parts[jaw][f"blade_{blade}"].append(_local(m, g))
    out = {"source": "robots/so101/sim/pi_sim_so101 (PI_SIM_FINRAY=rigid), scripts/build_finray_geometry.py",
           "license": "meshes: GauravMM, MakerWorld Exclusive License; derived hulls for our own use, do not publish",
           "closed_rad": closed, "fixed": [], "moving": []}
    for jaw in ("fixed", "moving"):
        pieces = parts[jaw]["jaw"]
        merged = _merge(pieces, args.jaw_hulls)
        v_pieces, v_merged = sum(_volume(p) for p in pieces), sum(_volume(h) for h in merged)
        print(f"{jaw} jaw: {len(pieces)} CoACD pieces {v_pieces * 1e6:.1f} cm3 -> {len(merged)} hulls "
              f"{v_merged * 1e6:.1f} cm3 (+{(v_merged / v_pieces - 1) * 100:.0f}%)")
        for i, h in enumerate(merged):
            out[jaw].append({"name": f"jaw{i}", "verts": np.round(h, 6).tolist()})
        for blade in ("blade_a", "blade_b"):
            h = _hull(np.concatenate(parts[jaw][blade]))
            out[jaw].append({"name": blade, "verts": np.round(h, 6).tolist()})
            print(f"  {jaw} {blade}: hull {len(h)} verts, extent {np.round(np.ptp(h, 0) * 1000, 1).tolist()} mm")

    # Tool point and gap spheres, with the blades closed: everything in the gripper frame first.
    d.qpos[m.jnt_qposadr[ja]] = closed
    mujoco.mj_forward(m, d)
    Rg, pg = d.xmat[gb].reshape(3, 3), d.xpos[gb]
    Rm, pm = d.xmat[mb].reshape(3, 3), d.xpos[mb]
    m_to_g = lambda p: ((p @ Rm.T + pm) - pg) @ Rg            # noqa: E731  moving-jaw frame -> gripper frame
    g_to_m = lambda p: ((p @ Rg.T + pg) - pm) @ Rm            # noqa: E731
    fixed_bl = np.concatenate(parts["fixed"]["blade_a"] + parts["fixed"]["blade_b"])
    moving_bl = m_to_g(np.concatenate(parts["moving"]["blade_a"] + parts["moving"]["blade_b"]))
    z_end = float(min(fixed_bl[:, 2].min(), moving_bl[:, 2].min()))
    z_tcp = z_end + TCP_SETBACK_M
    sl = lambda P: P[np.abs(P[:, 2] - z_tcp) < 0.0015]       # noqa: E731
    xf, xm = float(sl(fixed_bl)[:, 0].max()), float(sl(moving_bl)[:, 0].min())
    y = float(np.concatenate([fixed_bl, moving_bl])[:, 1].mean())
    tcp = np.array([(xf + xm) / 2, y, z_tcp])
    print(f"closed {np.degrees(closed):.1f} deg: blade ends z {z_end * 1000:.1f} mm, faces at the tool point x "
          f"{xf * 1000:.1f} (fixed) / {xm * 1000:.1f} (moving) mm -> tool point {np.round(tcp * 1000, 1).tolist()} mm "
          f"(stock: [-6.6, -0.2, -99.6])")
    out["tcp_in_gripper"] = np.round(tcp, 5).tolist()
    out["gap_spheres"] = {"r": SPHERE_R,
                          "fixed_in_gripper": np.round([xf - SPHERE_R, y, z_tcp], 6).tolist(),
                          "moving_in_jaw": np.round(g_to_m(np.array([xm + SPHERE_R, y, z_tcp])), 6).tolist()}
    OUT.write_text(json.dumps(out))
    print("wrote", OUT, f"({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
