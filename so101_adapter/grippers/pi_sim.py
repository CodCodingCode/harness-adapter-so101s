"""Builder ``pi_sim``: a gripper registered in the sim repo (robots/so101/sim/pi_sim_so101), in the twin.

Profiles with ``"builder": "pi_sim"`` point ``"assets"`` at the folder that repo's build.py writes for a gripper
(``<stem>_jaw.stl``, ``<stem>_blade_<a|b>_<part>.stl``, ``coacd/<stem>_jaw_*.stl`` and ``linkage.json`` for
stem = fixed / moving). The model is ported in its *rigid* mode: the same blade pieces and contact pads bolted
solid to the jaws (the compliant mode's pins would slow the twin ~4x, and collision checking / IK only need the
shapes). Jaw collision: the jaws' CoACD pieces; blades: their pad and wall boxes.

Everything else is generic and comes from the profile (so101_adapter.grippers.twin_build): the closing angle
(``set_closed``), the twin tool point, the mirror build and the rest opening.

The assets stay in the sim repo (their licence may not allow copying them). ``$SO101_GRIPPER_ASSETS`` overrides the
profile's ``"assets"`` folder if it moved.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


BLADE_RGBA = "0.1 0.1 0.11 1"
BLADE_FRICTION = 0.8                     # TPU on printed PLA (pi_sim PI_SIM_BLADE_FRICTION default)
PAD_CONTACT = {"solref": "0.004 1", "solimp": "0.99 0.999 0.0005 0.5 2"}
# body, stock jaw mesh, asset stem, pose of that mesh in the body (the pi_sim meshes share the stock frames)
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


def assets_dir(prof) -> Path:
    env = os.environ.get("SO101_GRIPPER_ASSETS", "").strip()
    d = Path(env).expanduser() if env else prof.path(prof.spec.get("assets"))
    if d is None:
        raise ValueError(f"gripper {prof.name!r}: builder pi_sim needs \"assets\" in gripper.json")
    return d


def _blade(asset, jaw, side, tag, src, stem, spec, pos, quat):
    """One blade, rigid: every piece's visual mesh plus its pads and wall boxes, on the jaw body."""
    name = f"{side}_{tag}_{stem}"
    blade_geom = {"friction": f"{BLADE_FRICTION} 5e-3 5e-4", "conaffinity": "0", "rgba": "1 0.5 0 1"}

    def add(part, pads, boxes):
        ET.SubElement(asset, "mesh", name=f"{name}_{part}", file=str(src / f"{stem}_{part}.stl"))
        ET.SubElement(jaw, "geom", {"class": f"{side}_visual"}, mesh=f"{name}_{part}",
                      material=f"{side}_{tag}_blade_material", pos=pos, quat=quat)
        for kind, contact, items in (("pad", PAD_CONTACT, pads), ("box", {}, boxes)):
            for i, b in enumerate(items):
                p, q = _on_mesh(pos.split(), quat.split(), b["pos"], b["quat"])
                ET.SubElement(jaw, "geom", {"class": f"{side}_collision_gripper", **contact, **blade_geom},
                              name=f"{name}_{part}_{kind}{i}", type="box", size=_numbers(b["size"]), pos=p, quat=q)

    add("base", [], spec["static"]["boxes"])
    for link in spec["links"]:
        add(link["name"], link["pads"], link["boxes"])


def build_jaws(prof, arm: ET.Element, side: str, pad_friction: float) -> None:
    """Replace one prefixed arm tree's stock jaws (visual + collision) with ``prof``'s jaws and rigid blades. The
    closing angle is set afterwards from the profile (twin_build.set_closed)."""
    src, tag = assets_dir(prof), prof.name
    if not (src / "linkage.json").exists():
        raise FileNotFoundError(f"gripper {tag!r}: sim repo model not found in {src} (set SO101_GRIPPER_ASSETS, "
                                "or SO101_GRIPPER=stock)")
    linkage = json.loads((src / "linkage.json").read_text())["blades"]
    asset = arm.find("asset")
    ET.SubElement(asset, "material", name=f"{side}_{tag}_blade_material", rgba=BLADE_RGBA)
    drop = {f"{side}_collision_gripper", f"{side}_collision_gripper_mesh", f"{side}_collision"}
    for body_name, mesh_name, stem, pos, quat in JAWS:
        body = arm.find(f".//body[@name='{side}_{body_name}']")
        for g in list(body.findall("geom")):
            if g.get("class", "") in drop:
                body.remove(g)
        jaw_mesh = f"{side}_{tag}_{stem}_jaw"
        ET.SubElement(asset, "mesh", name=jaw_mesh, file=str(src / f"{stem}_jaw.stl"))
        visual = body.find(f"geom[@mesh='{side}_{mesh_name}']")
        if visual is None:
            raise ValueError(f"{side}_{body_name}: no stock jaw visual {side}_{mesh_name}")
        visual.set("mesh", jaw_mesh)
        for letter in "ab":
            _blade(asset, body, side, tag, src, f"{stem}_blade_{letter}", linkage[f"{stem}_blade_{letter}"], pos, quat)
        pieces = sorted((src / "coacd").glob(f"{stem}_jaw_*.stl"))
        if not pieces:
            raise FileNotFoundError(f"no CoACD pieces {stem}_jaw_*.stl in {src / 'coacd'}")
        for f in pieces:
            mesh = f"{side}_{tag}_coacd_{f.stem}"
            ET.SubElement(asset, "mesh", name=mesh, file=str(f))
            g = ET.SubElement(body, "geom", type="mesh", mesh=mesh, pos=pos, quat=quat,
                              friction=f"{pad_friction} 5e-3 5e-4", rgba="1 0 0 1")
            g.set("class", f"{side}_collision_gripper")
