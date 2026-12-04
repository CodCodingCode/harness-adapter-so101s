"""The Fin-Ray grippers on both real arms (since 2026-12-02), in the twin.

so101_sim still builds the stock Menagerie jaws. ``real_grippers()`` swaps in, while the twin builds its model:

* **Fin-Ray jaws and blades**, from the sim repo's registered model (robots/so101/sim/pi_sim_so101, its scene.py
  ``_realistic_gripper`` / ``_finray_blade``; meshes, CoACD pieces and linkage.json in its assets/finray_gripper,
  built and registered by that repo's build.py). Ported in its *rigid* mode (PI_SIM_FINRAY=rigid): the same blade
  pieces and contact pads bolted solid to the jaws. The compliant mode's 120 pins per gripper would slow the twin ~4x,
  and collision checking / IK only need the shapes. Jaw collision: the Fin-Ray jaws' CoACD pieces; blades: their pad
  and wall boxes.
* **Gripper range**: closed = -0.283 rad, where the blades' knurled faces meet (the real servos are calibrated shut
  there: realrun/finray_calibration.json), open as before. ``gripper=0`` now means blades together.
* **The right arm's mirror build**: its fixed and moving jaws sit on the other sides of the wrist axis. Everything on
  the gripper body except the wrist camera (which did not move) is mirrored in the gripper frame's x, the same way
  realrun/finray.py mirrors the station model: geoms and inertia at M p with rotation M R M, meshes reflected
  (scale x -1), the moving jaw's body pose likewise and its hinge axis -M a so the same angle closes it.
* **Tool point** (the ``<arm>_gripperframe`` site every IK solve uses): moved to realrun.finray.TWIN_TOOL_POINT_M,
  the point with the same relation to the fixed blade's inner face and the finger ends as the stock jaws' point,
  which every grasp was tuned on (mirrored on the right arm). Its orientation is unchanged.

The meshes are "SO101 Robot Arm Fin-Ray Gripper" by GauravMM (MakerWorld Exclusive License): used in place from the
sim repo, not copied here. Set SO101_FINRAY_DIR if that folder moves. SO101_GRIPPER=stock keeps the stock jaws.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .realrun.finray import MIRRORED, TWIN_TOOL_POINT_M

FINRAY_DIR = Path(os.environ.get("SO101_FINRAY_DIR", Path(__file__).resolve().parents[3] / "so101" / "sim" /
                                 "pi_sim_so101" / "pi_sim" / "assets" / "finray_gripper"))
FINRAY_CLOSED_RAD = -0.283
FINRAY_BLADE_RGBA = "0.1 0.1 0.11 1"
BLADE_FRICTION = 0.8                     # TPU on printed PLA (pi_sim PI_SIM_BLADE_FRICTION default)
FINRAY_PAD_CONTACT = {"solref": "0.004 1", "solimp": "0.99 0.999 0.0005 0.5 2"}
# body, stock jaw mesh, Fin-Ray stem, pose of that mesh in the body (the Fin-Ray meshes share the stock frames)
JAWS = (("gripper", "wrist_roll_follower_so101_v1", "fixed", "0 -0.000218 0.00095", "0 1 0 0"),
        ("moving_jaw_so101_v1", "moving_jaw_so101_v1", "moving", "0 0 0.0189", "1 0 0 0"))


def _numbers(values):
    return " ".join(format(float(v), ".9g") for v in values)


def _on_mesh(pos, quat, p, q):
    """Pose (p, q) given in a mesh's frame -> the body frame, for a mesh geom placed at (pos, quat)."""
    import mujoco

    quat = np.asarray(quat, float) / np.linalg.norm(np.asarray(quat, float))
    out_p, out_q = np.zeros(3), np.zeros(4)
    mujoco.mju_rotVecQuat(out_p, np.asarray(p, float), quat)
    mujoco.mju_mulQuat(out_q, quat, np.asarray(q, float))
    return _numbers(np.round(out_p + np.asarray(pos, float), 7)), _numbers(np.round(out_q, 7))


def _blade(asset, jaw, side, stem, spec, pos, quat):
    """One Fin-Ray blade, rigid: every piece's visual mesh plus its pads and wall boxes, on the jaw body."""
    name = f"{side}_finray_{stem}"
    blade_geom = {"friction": f"{BLADE_FRICTION} 5e-3 5e-4", "conaffinity": "0", "rgba": "1 0.5 0 1"}

    def add(part, pads, boxes):
        ET.SubElement(asset, "mesh", name=f"{name}_{part}", file=str(FINRAY_DIR / f"{stem}_{part}.stl"))
        ET.SubElement(jaw, "geom", {"class": f"{side}_visual"}, mesh=f"{name}_{part}",
                      material=f"{side}_finray_blade_material", pos=pos, quat=quat)
        for kind, contact, items in (("pad", FINRAY_PAD_CONTACT, pads), ("box", {}, boxes)):
            for i, b in enumerate(items):
                p, q = _on_mesh(pos.split(), quat.split(), b["pos"], b["quat"])
                ET.SubElement(jaw, "geom", {"class": f"{side}_collision_gripper", **contact, **blade_geom},
                              name=f"{name}_{part}_{kind}{i}", type="box", size=_numbers(b["size"]), pos=p, quat=q)

    add("base", [], spec["static"]["boxes"])
    for link in spec["links"]:
        add(link["name"], link["pads"], link["boxes"])


def finray_jaws(arm: ET.Element, side: str, pad_friction: float) -> None:
    """Replace one prefixed arm tree's stock jaws (visual + collision) with the Fin-Ray jaws and rigid blades."""
    if not (FINRAY_DIR / "linkage.json").exists():
        raise FileNotFoundError(f"Fin-Ray model not found in {FINRAY_DIR} (set SO101_FINRAY_DIR, or SO101_GRIPPER=stock)")
    linkage = json.loads((FINRAY_DIR / "linkage.json").read_text())["blades"]
    asset = arm.find("asset")
    ET.SubElement(asset, "material", name=f"{side}_finray_blade_material", rgba=FINRAY_BLADE_RGBA)
    for elem, attr in ((arm.find(f".//joint[@name='{side}_gripper']"), "range"),
                       (arm.find(f"actuator/position[@name='{side}_gripper']"), "ctrlrange")):
        elem.set(attr, f"{FINRAY_CLOSED_RAD} {elem.get(attr).split()[1]}")
    drop = {f"{side}_collision_gripper", f"{side}_collision_gripper_mesh", f"{side}_collision"}
    for body_name, mesh_name, stem, pos, quat in JAWS:
        body = arm.find(f".//body[@name='{side}_{body_name}']")
        for g in list(body.findall("geom")):
            if g.get("class", "") in drop:
                body.remove(g)
        jaw_mesh = f"{side}_finray_{stem}_jaw"
        ET.SubElement(asset, "mesh", name=jaw_mesh, file=str(FINRAY_DIR / f"{stem}_jaw.stl"))
        visual = body.find(f"geom[@mesh='{side}_{mesh_name}']")
        if visual is None:
            raise ValueError(f"{side}_{body_name}: no stock jaw visual {side}_{mesh_name}")
        visual.set("mesh", jaw_mesh)
        for letter in "ab":
            _blade(asset, body, side, f"{stem}_blade_{letter}", linkage[f"{stem}_blade_{letter}"], pos, quat)
        pieces = sorted((FINRAY_DIR / "coacd").glob(f"{stem}_jaw_*.stl"))
        if not pieces:
            raise FileNotFoundError(f"no CoACD pieces {stem}_jaw_*.stl in {FINRAY_DIR / 'coacd'}")
        for f in pieces:
            mesh = f"{side}_finray_coacd_{f.stem}"
            ET.SubElement(asset, "mesh", name=mesh, file=str(f))
            g = ET.SubElement(body, "geom", type="mesh", mesh=mesh, pos=pos, quat=quat,
                              friction=f"{pad_friction} 5e-3 5e-4", rgba="1 0 0 1")
            g.set("class", f"{side}_collision_gripper")


# ------------------------------------------------------------------------------------------- mirror build
_M = np.diag([-1.0, 1.0, 1.0])


def _vec(e, attr, default):
    return np.array([float(v) for v in e.get(attr, default).split()])


def _mirror_pose(e) -> None:
    """pos -> M pos, rotation R -> M R M (quaternion (w, x, -y, -z))."""
    for unsupported in ("euler", "axisangle", "xyaxes", "zaxis", "fromto"):
        if e.get(unsupported) is not None:
            raise ValueError(f"cannot mirror {e.tag} {e.get('name')}: uses {unsupported}")
    if e.get("pos") is not None:
        e.set("pos", _numbers(_M @ _vec(e, "pos", "0 0 0")))
    if e.get("quat") is not None:
        w, x, y, z = _vec(e, "quat", "1 0 0 0")
        e.set("quat", _numbers((w, x, -y, -z)))


def _mirrored_mesh(asset, meshes: dict, name: str) -> str:
    """A reflected copy (in its own x) of mesh asset ``name``."""
    new = f"{name}_mirrored"
    if new not in meshes:
        src = meshes[name]
        copy = ET.SubElement(asset, "mesh", dict(src.attrib))
        copy.set("name", new)
        sx, sy, sz = _vec(src, "scale", "1 1 1")
        copy.set("scale", _numbers((-sx, sy, sz)))
        meshes[new] = copy
    return new


def _mirror_contents(body, asset, meshes, skip) -> None:
    """Mirror everything a body holds, in the body's own frame (child bodies: their pose, then their contents)."""
    for e in list(body):
        if e.tag == "body":
            if e.get("name") in skip:
                continue
            _mirror_pose(e)
            for j in e.findall("joint"):
                if j.get("pos") is not None:
                    j.set("pos", _numbers(_M @ _vec(j, "pos", "0 0 0")))
                j.set("axis", _numbers(-(_M @ _vec(j, "axis", "0 0 1"))))
            _mirror_contents(e, asset, meshes, skip)
        elif e.tag in ("geom", "site", "inertial"):
            _mirror_pose(e)
            if e.tag == "inertial" and e.get("fullinertia") is not None:
                xx, yy, zz, xy, xz, yz = _vec(e, "fullinertia", "")
                e.set("fullinertia", _numbers((xx, yy, zz, -xy, -xz, yz)))
            if e.tag == "geom" and e.get("mesh"):
                e.set("mesh", _mirrored_mesh(asset, meshes, e.get("mesh")))


def mirror_gripper(arm: ET.Element, side: str) -> None:
    """The mirror build: reflect the gripper body's contents (fixed jaw, servo, blades, moving jaw subtree) in the
    gripper frame's x. The wrist camera mount body stays where it is (the real wrist cameras did not move)."""
    grip = arm.find(f".//body[@name='{side}_gripper']")
    asset = arm.find("asset")
    meshes = {m.get("name"): m for m in asset.findall("mesh")}
    _mirror_contents(grip, asset, meshes, skip={f"{side}_camera_mount"})


def set_tool_point(arm: ET.Element, side: str) -> None:
    site = arm.find(f".//body[@name='{side}_gripper']/site[@name='{side}_gripperframe']")
    if site is None:
        raise ValueError(f"no {side}_gripperframe site on {side}_gripper")
    site.set("pos", _numbers(TWIN_TOOL_POINT_M[side]))


REST_OPENING_MIRRORED = 0.25   # twin, home pose: 17 mm from the shoulder (30 %: 10 mm; 40 %: 6 mm into it)


def rest_opening(arm: str) -> float:
    """Where the twin leaves this arm's gripper when idle: fully open, except the mirror build's."""
    if os.environ.get("SO101_GRIPPER", "finray") == "stock" or arm not in MIRRORED:
        return 1.0
    return REST_OPENING_MIRRORED


@contextmanager
def real_grippers():
    """While active, so101_sim model builds get the Fin-Ray grippers (right arm mirrored) instead of the stock jaws.
    Hooks so101_sim.scene._realistic_gripper (the per-arm gripper build); nothing in so101_sim is edited."""
    if os.environ.get("SO101_GRIPPER", "finray") == "stock":
        yield
        return
    from so101_sim import scene

    original = scene._realistic_gripper

    def finray(arm, side):
        finray_jaws(arm, side, scene.PAD_FRICTION)
        set_tool_point(arm, side)          # before mirroring: TWIN_TOOL_POINT_M is already per arm (mirrored on the right)
        if side in MIRRORED:
            site = arm.find(f".//site[@name='{side}_gripperframe']")
            kept = dict(site.attrib)               # the tool point is already per arm; its orientation stays as is
            mirror_gripper(arm, side)
            site.attrib.clear()
            site.attrib.update(kept)

    scene._realistic_gripper = finray
    try:
        yield
    finally:
        scene._realistic_gripper = original
