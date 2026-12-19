"""Put the active gripper profile into the twin while so101_sim builds its model (nothing in so101_sim is edited).

so101_sim builds each arm's gripper in ``scene._realistic_gripper(arm, side)``. ``installed()`` wraps that hook:

1. the stock build runs (its CoACD jaw collision), unless the profile's builder replaces it entirely (Fin-Ray);
2. the profile's parts go on: STL visuals, and the collision pieces scripts/build_gripper.py made, replacing the
   stock jaw on every body the profile ``replace``s;
3. the gripper joint's closed end moves to the profile's closing angle (gripper 0 = fingertips together);
4. the IK point (``<arm>_gripperframe`` site) moves to the profile's twin tool point;
5. a mirror-build arm gets everything on its gripper body reflected in the gripper frame's x (the wrist camera mount
   excepted), with the moving jaw's hinge flipped so the same angle closes it.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from contextlib import contextmanager

import numpy as np

from .geometry import BODY, STOCK_MESH
from .profile import GripperProfile, active

_M = np.diag([-1.0, 1.0, 1.0])


def numbers(values) -> str:
    return " ".join(format(float(v), ".9g") for v in values)


def _vec(e, attr, default):
    return np.array([float(v) for v in e.get(attr, default).split()])


def _drop_classes(side: str) -> set[str]:
    return {f"{side}_collision_gripper", f"{side}_collision_gripper_mesh", f"{side}_collision"}


# ------------------------------------------------------------------------------------------- generic STL parts
def apply_stl(prof: GripperProfile, arm: ET.Element, side: str, pad_friction: float) -> None:
    geo = prof.geometry()
    asset = arm.find("asset")
    for on in ("fixed", "moving"):
        if not prof.replaces(on):
            continue
        body = arm.find(f".//body[@name='{side}_{BODY[on]}']")
        for g in list(body.findall("geom")):
            if g.get("class", "") in _drop_classes(side) or g.get("mesh") == f"{side}_{STOCK_MESH[on][0]}":
                body.remove(g)
    used = {g.get("mesh") for g in arm.iter("geom") if g.get("mesh")}
    for m in list(asset.findall("mesh")):                   # the stock jaws' collision pieces, now unused
        if m.get("name", "").startswith(f"{side}_coacd_") and m.get("name") not in used:
            asset.remove(m)
    tag = f"{side}_{prof.name}"
    for i, part in enumerate(prof.parts()):
        body = arm.find(f".//body[@name='{side}_{BODY[part.on]}']")
        mat = f"{tag}_{part.name}_material"
        ET.SubElement(asset, "material", name=mat, rgba=numbers(part.rgba))
        mesh = f"{tag}_{part.name}"
        ET.SubElement(asset, "mesh", name=mesh, file=str(part.mesh), scale=numbers([part.scale] * 3))
        ET.SubElement(body, "geom", {"class": f"{side}_visual"}, mesh=mesh, material=mat,
                      pos=numbers(part.pose.pos), quat=numbers(part.pose.quat))
        friction = part.friction if part.friction is not None else pad_friction
        for j, f in enumerate(geo["pieces"].get(part.name, [])):
            pm = f"{tag}_{part.name}_c{j}"
            ET.SubElement(asset, "mesh", name=pm, file=str(prof.build_dir / f))
            g = ET.SubElement(body, "geom", type="mesh", mesh=pm, friction=f"{friction} 5e-3 5e-4", rgba="1 0 0 1")
            g.set("class", f"{side}_collision_gripper")


def set_closed(arm: ET.Element, side: str, closed: float, opened: float | None = None) -> None:
    for elem, attr in ((arm.find(f".//joint[@name='{side}_gripper']"), "range"),
                       (arm.find(f"actuator/position[@name='{side}_gripper']"), "ctrlrange")):
        hi = elem.get(attr).split()[1] if opened is None else opened
        elem.set(attr, f"{closed:.9g} {float(hi):.9g}")


def set_tool_point(arm: ET.Element, side: str, point) -> None:
    site = arm.find(f".//body[@name='{side}_gripper']/site[@name='{side}_gripperframe']")
    if site is None:
        raise ValueError(f"no {side}_gripperframe site on {side}_gripper")
    site.set("pos", numbers(point))


# ------------------------------------------------------------------------------------------- mirror build
def _mirror_pose(e) -> None:
    """pos -> M pos, rotation R -> M R M (quaternion (w, x, -y, -z))."""
    for unsupported in ("euler", "axisangle", "xyaxes", "zaxis", "fromto"):
        if e.get(unsupported) is not None:
            raise ValueError(f"cannot mirror {e.tag} {e.get('name')}: uses {unsupported}")
    if e.get("pos") is not None:
        e.set("pos", numbers(_M @ _vec(e, "pos", "0 0 0")))
    if e.get("quat") is not None:
        w, x, y, z = _vec(e, "quat", "1 0 0 0")
        e.set("quat", numbers((w, x, -y, -z)))


def _mirrored_mesh(asset, meshes: dict, name: str) -> str:
    """A reflected copy (in its own x) of mesh asset ``name``."""
    new = f"{name}_mirrored"
    if new not in meshes:
        src = meshes[name]
        copy = ET.SubElement(asset, "mesh", dict(src.attrib))
        copy.set("name", new)
        sx, sy, sz = _vec(src, "scale", "1 1 1")
        copy.set("scale", numbers((-sx, sy, sz)))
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
                    j.set("pos", numbers(_M @ _vec(j, "pos", "0 0 0")))
                j.set("axis", numbers(-(_M @ _vec(j, "axis", "0 0 1"))))
            _mirror_contents(e, asset, meshes, skip)
        elif e.tag in ("geom", "site", "inertial"):
            _mirror_pose(e)
            if e.tag == "inertial" and e.get("fullinertia") is not None:
                xx, yy, zz, xy, xz, yz = _vec(e, "fullinertia", "")
                e.set("fullinertia", numbers((xx, yy, zz, -xy, -xz, yz)))
            if e.tag == "geom" and e.get("mesh"):
                e.set("mesh", _mirrored_mesh(asset, meshes, e.get("mesh")))


def mirror_gripper(arm: ET.Element, side: str) -> None:
    """Reflect the gripper body's contents (fixed jaw, servo, fingers, moving jaw subtree) in the gripper frame's x.
    The wrist camera mount body stays where it is."""
    grip = arm.find(f".//body[@name='{side}_gripper']")
    asset = arm.find("asset")
    meshes = {m.get("name"): m for m in asset.findall("mesh")}
    _mirror_contents(grip, asset, meshes, skip={f"{side}_camera_mount"})


# ------------------------------------------------------------------------------------------- the hook
def build_arm(prof: GripperProfile, arm: ET.Element, side: str, stock_build, pad_friction: float) -> None:
    if prof.builder == "pi_sim":
        from .pi_sim import build_jaws

        build_jaws(prof, arm, side, pad_friction)
        set_closed(arm, side, prof.closed_rad(), prof.open_rad())
    else:
        stock_build(arm, side)
        if prof.builder == "stl":
            apply_stl(prof, arm, side, pad_friction)
            set_closed(arm, side, prof.closed_rad(), prof.open_rad())
    point = prof.twin_tool_point(side)
    if point is not None:
        # per arm already (mirrored on a mirror-build arm), so it is set before mirroring and kept as is
        set_tool_point(arm, side, point)
    if prof.mirrored(side):
        site = arm.find(f".//site[@name='{side}_gripperframe']")
        kept = dict(site.attrib)
        mirror_gripper(arm, side)
        site.attrib.clear()
        site.attrib.update(kept)


@contextmanager
def installed(prof: GripperProfile | None = None):
    """While active, so101_sim model builds carry ``prof`` (default: the active profile) on both arms."""
    prof = prof or active()
    if prof.builder == "stock":
        yield prof
        return
    from so101_sim import scene

    original = scene._realistic_gripper

    def hook(arm, side):
        build_arm(prof, arm, side, original, scene.PAD_FRICTION)

    scene._realistic_gripper = hook
    try:
        yield prof
    finally:
        scene._realistic_gripper = original
