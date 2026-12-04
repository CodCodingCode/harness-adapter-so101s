"""The real wrist camera hardware on each SO-101 follower, in the twin, so collision checks see it.

The calibrated twin (robots/sim/so101_sim) builds each arm from the MuJoCo Menagerie SO-101, whose wrist camera is a
stand-in: a Menagerie mount mesh plus two 3 mm collision plates (``<side>_camera_box1/2``) down by the fingers. The
real arms carry TheRobotStudio's 32x32 UVC wrist camera mount holding an InnoMaker U20CAM-1080P-S1 module (32 mm
cube), which sticks out behind the gripper. With the stand-in, nothing (physics, MuJoCo contact checks, the PyRoki
collision spheres in pyroki_ik.py) knew the bracket and camera were there.

``real_wrist_mounts()`` swaps them in while the twin builds its model:
  * bracket: visual mesh + four collision boxes, one per straight section of its bent 4 mm strip (they cover every
    point of the mesh surface to 0.3 mm);
  * camera module: visual mesh + the same mesh as a collision shape (MuJoCo collides it as its convex hull).
The camera_mount body keeps the Menagerie parts' mass properties, so the fitted servo dynamics still hold, and the
sim's wrist *camera* (pose, lens) keeps its calibration: only the hardware around it changes.

Ported from rl-pinch/pi_sim/wrist_camera.py (same constants, fitted 2026-11-20); meshes and poses from
TheRobotStudio SO-ARM100 (Apache-2.0), see assets/robotstudio_wrist_camera_mount/UPSTREAM.json.
No contact exclusions on purpose: the arm can fold its wrist back far enough for this bracket to reach its own upper
arm, and the checks must see that.

SO101_WRIST_MOUNT=menagerie keeps the stand-in.
"""

from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np

VENDOR = Path(__file__).parent / "assets" / "robotstudio_wrist_camera_mount"
# TheRobotStudio so101_new_calib_camera.xml, in the gripper body frame. Menagerie's <side>_camera_mount body sits at
# the gripper origin with no rotation, so these are also poses in that body.
BRACKET_POS = (-0.0150, 0.0240, -0.0315)
BRACKET_QUAT = (0.4997981226682881, -0.5001999599912927, 0.4998017973423795, -0.5001999599912927)
MODULE_IN_BRACKET_POS = (-0.04941, -0.03813, 0.0175)
MODULE_IN_BRACKET_QUAT = (0.37978693649389456, -0.5964584309361936, -0.37978833153177, -0.596456240026065)
MENAGERIE_PARTS = ("wrist_roll_follower_so101_camera_mount", "wrist_camera_pcb", "wrist_camera_lens",
                   "camera_box1", "camera_box2")
# The bracket STL is a 2D profile extruded 35 mm along its z: foot against the gripper, a 45-degree web, the tilted
# plate the module bolts under, and the mounting tab (mid-depth only). One box per section, in the bracket's STL
# frame: name: (centre mm, half-size mm, rotation about z in degrees).
BRACKET_BOXES = {
    "foot": ((-6.25, -24.80, 17.5), (6.25, 2.20, 17.5), 0.0),
    "tab": ((-1.00, -13.05, 12.3), (3.00, 9.55, 8.8), 0.0),
    "web": ((-22.93, -33.97, 17.5), (15.82, 2.52, 17.5), 45.0),
    "plate": ((-47.24, -36.49, 17.5), (17.86, 2.43, 17.5), -24.78),
}


def _numbers(values):
    return " ".join(format(float(v), ".17g") for v in values)


def _in_bracket(pos, quat):
    """A pose given in the bracket frame, as a pose in the camera_mount body."""
    qb = np.asarray(BRACKET_QUAT) / np.linalg.norm(BRACKET_QUAT)
    q = np.asarray(quat, float) / np.linalg.norm(quat)
    offset, out = np.zeros(3), np.zeros(4)
    mujoco.mju_rotVecQuat(offset, np.asarray(pos, float), qb)
    mujoco.mju_mulQuat(out, qb, q)
    return np.asarray(BRACKET_POS) + offset, out


def _module_pose():
    return _in_bracket(MODULE_IN_BRACKET_POS, MODULE_IN_BRACKET_QUAT)


def _inherited_childclass(arm, body):
    parents = {child: parent for parent in arm.iter() for child in parent}
    node = body
    while node is not None:
        if node.tag == "body" and node.get("childclass"):
            return node.get("childclass")
        node = parents.get(node)
    return None


def _mass_properties(arm, body):
    """Mass, centre of mass, principal frame and inertia MuJoCo gives ``body``, compiled alone with the arm's
    defaults and only the meshes it uses."""
    mini = ET.Element("mujoco")
    ET.SubElement(mini, "compiler", angle="radian", autolimits="true")
    mini.append(copy.deepcopy(arm.find("default")))
    asset = ET.SubElement(mini, "asset")
    used = {g.get("mesh") for g in body.iter("geom") if g.get("mesh")}
    asset.extend(copy.deepcopy(m) for m in arm.findall("asset/mesh") if m.get("name") in used)
    asset.extend(copy.deepcopy(m) for m in arm.findall("asset/material"))
    alone = copy.deepcopy(body)
    for camera in alone.findall("camera"):
        alone.remove(camera)
    childclass = _inherited_childclass(arm, body)
    if childclass:
        alone.set("childclass", childclass)
    ET.SubElement(mini, "worldbody").append(alone)
    model = mujoco.MjModel.from_xml_string(ET.tostring(mini, encoding="unicode"))
    i = model.body(body.get("name")).id
    return model.body_mass[i], model.body_ipos[i], model.body_iquat[i], model.body_inertia[i]


def add_wrist_camera(arm: ET.Element, side: str) -> None:
    """Swap the Menagerie camera mount, PCB, lens and collision plates of one prefixed arm tree for the real
    bracket and module, drawn and collidable."""
    body = arm.find(f".//body[@name='{side}_camera_mount']")
    mass, ipos, iquat, inertia = _mass_properties(arm, body)
    stock = {f"{side}_{name}" for name in MENAGERIE_PARTS}
    removed = [g for g in body.findall("geom") if g.get("name") in stock or g.get("mesh") in stock]
    if len(removed) != len(MENAGERIE_PARTS):
        raise ValueError(f"{side}_camera_mount: expected the Menagerie {MENAGERIE_PARTS}, found {len(removed)} of them")
    for g in removed:
        body.remove(g)
    body.insert(0, ET.Element("inertial", pos=_numbers(ipos), quat=_numbers(iquat), mass=format(float(mass), ".17g"),
                              diaginertia=_numbers(inertia)))
    asset = arm.find("asset")
    ET.SubElement(asset, "mesh", name=f"{side}_wrist_camera_mount_so101_v1",
                  file=str(VENDOR / "wrist_camera_mount_so101_v1.stl"), scale="0.001 0.001 0.001")
    ET.SubElement(asset, "mesh", name=f"{side}_innomaker_u20cam_1080p_s1", file=str(VENDOR / "wrist_camera_so101_v1.stl"))
    visual = {"type": "mesh", "contype": "0", "conaffinity": "0", "group": "2"}
    ET.SubElement(body, "geom", name=f"{side}_wrist_camera_bracket", mesh=f"{side}_wrist_camera_mount_so101_v1",
                  pos=_numbers(BRACKET_POS), quat=_numbers(BRACKET_QUAT),
                  material=f"{side}_wrist_roll_follower_so101_v1_material", **visual)
    pos, quat = _module_pose()
    ET.SubElement(body, "geom", name=f"{side}_wrist_camera_module", mesh=f"{side}_innomaker_u20cam_1080p_s1",
                  pos=_numbers(pos), quat=_numbers(quat), material=f"{side}_sts3215_03a_v1_material", **visual)
    collision = {"class": f"{side}_collision_gripper"}      # the class the Menagerie camera plates used
    for part, (centre, half, angle) in BRACKET_BOXES.items():
        a = np.radians(angle) / 2
        p, q = _in_bracket(np.asarray(centre) / 1000, (np.cos(a), 0.0, 0.0, np.sin(a)))
        ET.SubElement(body, "geom", name=f"{side}_wrist_camera_{part}_collision", type="box",
                      size=_numbers(np.asarray(half) / 1000), pos=_numbers(p), quat=_numbers(q), **collision)
    ET.SubElement(body, "geom", name=f"{side}_wrist_camera_module_collision", type="mesh",
                  mesh=f"{side}_innomaker_u20cam_1080p_s1", pos=_numbers(pos), quat=_numbers(quat), **collision)


@contextmanager
def real_wrist_mounts():
    """While active, every so101_sim model build gets the real wrist camera hardware on both arms (it hooks the
    per-arm gripper customisation in so101_sim.scene; nothing in so101_sim is edited)."""
    if os.environ.get("SO101_WRIST_MOUNT", "robotstudio") == "menagerie":
        yield
        return
    from so101_sim import scene

    original = scene._realistic_gripper

    def with_mount(arm, side):
        original(arm, side)
        add_wrist_camera(arm, side)

    scene._realistic_gripper = with_mount
    try:
        yield
    finally:
        scene._realistic_gripper = original
