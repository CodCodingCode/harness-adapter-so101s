"""Build a gripper profile from its STL files, then check it in the twin and the station model.

    .venv/bin/python scripts/build_gripper.py grippers/my_gripper          # or a profile name
    .venv/bin/python scripts/build_gripper.py my_gripper --no-check        # geometry only

Writes, in the profile folder:

    build/geometry.json      closing angle, tool points (station and twin), gap points, convex hulls per jaw
    build/collision/*.stl    the convex collision pieces (gripper / moving-jaw body frame, metres)
    build/preview.png        the left gripper open and closed in the twin, side and front (unless --no-check)

Run it again after any change to the STLs or gripper.json. See grippers/README.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from so101_adapter.grippers import geometry as G  # noqa: E402
from so101_adapter.grippers.profile import STOCK_STATION_TCP, load  # noqa: E402


def mm(v) -> list:
    return np.round(np.asarray(v, float) * 1000, 1).tolist()


def build(prof) -> dict:
    import trimesh

    parts = prof.parts()
    out_dir = prof.build_dir / "collision"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.stl"):
        old.unlink()
    for p in parts:
        G.prepare(p)
        print(f"  {p.on:6s} {p.name}: {p.mesh.name} ({'mm' if p.scale < 1 else 'm'}), "
              f"{len(p.pieces)} collision piece(s), finger={p.finger}")
    spec = prof.spec
    r = G.analyze(parts, closed_rad=spec.get("closed_rad"), open_rad=spec.get("open_rad"))
    geo = {"source": f"scripts/build_gripper.py {prof.root}", "built": dt.datetime.now().isoformat(timespec="seconds"),
           "license": spec.get("license", ""), "closed_rad": r["closed_rad"], "open_rad": r["open_rad"],
           "tcp_in_gripper": np.round(r["tcp_in_gripper"], 6).tolist(),
           "twin_tool_point": np.round(r["twin_tool_point"], 6).tolist(),
           "gap_spheres": {"r": r["gap_spheres"]["r"],
                           "fixed_in_gripper": np.round(r["gap_spheres"]["fixed_in_gripper"], 6).tolist(),
                           "moving_in_jaw": np.round(r["gap_spheres"]["moving_in_jaw"], 6).tolist()},
           "fixed": [], "moving": [], "pieces": {}}
    for p in parts:
        geo["pieces"][p.name] = []
        for i, piece in enumerate(p.pieces):
            rel = f"collision/{p.name}_{i}.stl"
            trimesh.convex.convex_hull(piece).export(str(prof.build_dir / rel))
            geo["pieces"][p.name].append(rel)
            geo[p.on].append({"name": f"{p.name}_{i}", "verts": np.round(G.hull(piece), 6).tolist()})
    (prof.build_dir / "geometry.json").write_text(json.dumps(geo, indent=1))
    f, s = r["faces"], r["stock_faces"]
    print(f"closed at {np.degrees(r['closed_rad']):.1f} deg (stock {np.degrees(s['closed']):.1f}); "
          f"fingers end {(f['z_end'] - s['z_end']) * -1000:+.1f} mm vs stock")
    print(f"station tool point {mm(r['tcp_in_gripper'])} mm (stock {mm(STOCK_STATION_TCP)})")
    print(f"twin tool point    {mm(r['twin_tool_point'])} mm (stock {mm(G.stock_arm()['twin_site'])})")
    print(f"wrote {prof.build_dir / 'geometry.json'}")
    return geo


def check(prof) -> None:
    """The twin builds with the gripper; it closes, opens and rests clear of its own arm; the station model too."""
    import mujoco

    os.environ["SO101_GRIPPER"] = str(prof.root)
    from so101_adapter.grippers.profile import load as reload
    from so101_adapter.twin import HOME_Q, So101Twin

    prof = reload(str(prof.root))
    twin = So101Twin("pick_place")
    twin.reset(seed=0, randomize=False)
    for arm in ("left", "right"):
        rest = prof.rest_opening(arm)
        hits = {o: twin.jaw_collisions(arm, HOME_Q, o) for o in (0.0, rest)}
        bad = {o: h for o, h in hits.items() if h}
        print(f"twin {arm}: {'clear' if not bad else 'HITS ' + str(bad)} at home (closed and rest {rest:.2f})")
    try:
        from so101_adapter.grippers.station import rig_model

        rm = rig_model(prof)
        t = rm.jaw_gap("left")
        print(f"station model: jaw gap {t[0, 1] * 1000:.1f} mm closed, {t[-1, 1] * 1000:.1f} mm fully open")
    except ImportError as e:
        print(f"station model: skipped ({e})")

    m, d = twin.model, twin.data
    r = mujoco.Renderer(m, 360, 360)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    sid = m.site("left_gripperframe").id
    tiles = []
    for opening in (1.0, 0.0):
        twin.set_arm_joints("left", HOME_Q, gripper=opening)
        mujoco.mj_forward(m, d)
        for az in (270.0, 0.0):
            cam.lookat[:] = d.site_xpos[sid] + np.array([0, 0, 0.03])
            cam.distance, cam.azimuth, cam.elevation = 0.16, az, -10.0
            r.update_scene(d, cam)
            tiles.append(r.render())
    img = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    from PIL import Image

    Image.fromarray(img).save(prof.build_dir / "preview.png")
    print(f"wrote {prof.build_dir / 'preview.png'} (top: open, bottom: closed; left: side, right: front)")
    twin.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile", help="profile name or folder (with gripper.json)")
    ap.add_argument("--no-check", action="store_true", help="skip the twin / station checks and the preview")
    a = ap.parse_args()
    prof = load(a.profile)
    if prof.builder != "stl":
        sys.exit(f"{prof.name}: builder {prof.builder!r} is built elsewhere (only 'stl' profiles are built here)")
    print(f"building gripper {prof.name!r} from {prof.root}")
    build(prof)
    if not a.no_check:
        check(prof)


if __name__ == "__main__":
    main()
