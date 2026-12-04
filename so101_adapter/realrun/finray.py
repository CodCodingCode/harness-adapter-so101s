"""The Fin-Ray grippers on both real arms (since 2026-12-02) for the live bridge.

The station model (harness-0d's ``rig_geometry.json``) and the twin (``robots/sim/so101_sim``) still describe the stock
jaws. Neither file is edited here. This module gives the live executor:

- ``rig_geometry()``: the station geometry with each arm's jaws replaced by the Fin-Ray hulls (finray_geometry.json,
  built by scripts/build_finray_geometry.py from the sim repo's registered Fin-Ray model). It also carries the
  gripper's range measured on the real servos (finray_calibration.json) and the station's tool point.
- ``twin_tool_offset()``: how far the twin's IK point moves so that it keeps the same relation to the fixed blade's
  inner face and to the finger ends as with the stock jaws (the point all grasps were tuned on).

The RIGHT arm's gripper is a mirror build (2026-12-02): its fixed and moving jaws sit on the other sides of the wrist
axis (gripper-frame x -> -x) and its gripper servo turns the other way. Seen from both its wrist camera and the
overhead camera, its moving blade opens the opposite way from the model's; the station flips that servo's units
(so101_real.GRIPPER_CLOSES_UP). The wrist cameras did not move. So for the right arm every jaw shape, the moving jaw's
hinge and the tool points are mirrored here.

The tool point in the pose rows sent to the station must be the station's own TCP_IN_GRIPPER (C:\\robot\\real\\
dream_kin.py, one per arm), because the station solves those poses back into joints. ``STATION_TCP`` is the value
deployed there; change both together.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE / "finray_geometry.json"
CALIBRATION = HERE / "finray_calibration.json"
STOCK_CLOSED_RAD = -0.174533          # the station model's gripper 0 with the stock jaws' servo limit
STOCK_TCP = (-0.0066, -0.0002, -0.0996)
MIRRORED = {"right"}                  # arms whose gripper is the mirror build (x -> -x in the gripper frame)
# Between the closed blades, 4.8 mm back from their ends (finray_geometry.json tcp_in_gripper), per arm.
FINRAY_TCP = {"left": (-0.0141, 0.0001, -0.1036), "right": (0.0141, 0.0001, -0.1036)}
# Must equal TCP_IN_GRIPPER in the station's dream_kin.py: the pose rows are solved there with this point.
STATION_TCP = FINRAY_TCP
# Twin IK point for the Fin-Ray, gripper frame (m). Stock: the twin's gripperframe site (12.0, -0.2, -98.1) mm, between
# the open jaws. Fin-Ray: the fixed blade's inner face sits 6.2 mm further toward -x than the stock fixed jaw's at the
# tool height and the blade ends reach 4.0 mm further -> (5.8, -0.2, -102.1) mm; the mirror build: (-5.8, -0.2, -102.1).
TWIN_TOOL_POINT_M = {"left": np.array([0.0058, -0.00022, -0.10213]), "right": np.array([-0.0058, -0.00022, -0.10213])}
GAP_SPHERES = ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")
_M = np.diag([-1.0, 1.0, 1.0])        # the mirror, in the gripper frame and in each body's own frame


@lru_cache(maxsize=1)
def hulls() -> dict:
    return json.loads(GEOMETRY.read_text())


def calibration() -> dict:
    """Per arm: {"closed_rad", "open_rad", ...}: the model angles at gripper 0 and 100 as calibrated on the servos."""
    return json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}


def closed_rad(side: str) -> float:
    return float(calibration().get(side, {}).get("closed_rad", STOCK_CLOSED_RAD))


def open_rad(side: str) -> float | None:
    v = calibration().get(side, {}).get("open_rad")
    return None if v is None else float(v)


def _find(tree: list, name: str) -> dict | None:
    for b in tree:
        if b["name"] == name:
            return b
        hit = _find(b["children"], name)
        if hit is not None:
            return hit
    return None


def _mesh_geom(name: str, verts) -> dict:
    return {"name": name, "type": 7, "size": [0.0, 0.0, 0.0], "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0],
            "contype": 1, "conaffinity": 1, "group": 3, "mesh": np.asarray(verts, float).ravel().tolist()}


def _sphere(name: str, pos, r: float) -> dict:
    # measuring point for RigModel.jaw_gap only: no contact
    return {"name": name, "type": 2, "size": [r, 0.0, 0.0], "pos": list(pos), "quat": [1.0, 0.0, 0.0, 0.0],
            "contype": 0, "conaffinity": 0, "group": 4}


def _is_stock_jaw(gd: dict, side: str, body: str) -> bool:
    name = gd.get("name") or ""
    if body.endswith("_moving_jaw_so101_v1"):
        return True                                   # the whole moving jaw is replaced
    # gripper body: the fixed jaw's named shapes and its unnamed hull mesh; keep the wrist block (unnamed box)
    return f"{side}_fixed_jaw" in name or (not name and gd["type"] == 7)


def _quat2mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _mat2quat(R) -> list[float]:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q.tolist()


def _mirror_moving_jaw(jaw: dict) -> None:
    """Mirror the moving-jaw body in its parent's x: pos -> M pos, R -> M R M (a proper rotation; the body's own
    contents are mirrored in local x to match), hinge axis -> -M a so the same angle closes the mirrored jaw."""
    R = _quat2mat(jaw["quat"])
    jaw["pos"] = (_M @ np.asarray(jaw["pos"], float)).tolist()
    jaw["quat"] = _mat2quat(_M @ R @ _M)
    for j in jaw["joints"]:
        j["axis"] = (-(_M @ np.asarray(j["axis"], float))).tolist()
        j["pos"] = (_M @ np.asarray(j["pos"], float)).tolist()


def rig_geometry(base: dict | None = None) -> dict:
    """The station geometry with Fin-Ray jaws on both arms (a copy). ``base`` defaults to harness-0d's STOCK export,
    rig_geometry.json (not rigmodel.GEOMETRY_PATH: since 2026-12-02 21:09 that points at their Fin-Ray file, which is
    this function's own output)."""
    if base is None:
        import harness.real.rigmodel as rigmodel

        stock = getattr(rigmodel, "STOCK_GEOMETRY_PATH", Path(rigmodel.__file__).resolve().parent / "rig_geometry.json")
        base = json.loads(Path(stock).read_text())
    for a in base["arms"].values():
        names = json.dumps(a["tree"])
        if "_jaw_finray_" in names:
            raise ValueError("the base geometry already has the Fin-Ray jaws: pass the stock rig_geometry.json")
    g = copy.deepcopy(base)
    h = hulls()
    sph = h["gap_spheres"]
    for side, a in g["arms"].items():
        grip = _find(a["tree"], f"{side}_gripper")
        jaw = _find(a["tree"], f"{side}_moving_jaw_so101_v1")
        if grip is None or jaw is None:
            raise ValueError(f"{side}: no gripper / moving jaw body in the station geometry")
        mirror = side in MIRRORED
        flip = (lambda v: np.asarray(v, float).reshape(-1, 3) @ _M) if mirror else \
            (lambda v: np.asarray(v, float).reshape(-1, 3))                             # noqa: E731
        for body, key in ((grip, "fixed"), (jaw, "moving")):
            kept = [gd for gd in body["geoms"] if not _is_stock_jaw(gd, side, body["name"])]
            # names contain "<side>_fixed_jaw" / "jaw" so RigModel counts them as fingers (table and gap checks)
            kept += [_mesh_geom(f"{side}_{key}_jaw_finray_{p['name']}", flip(p["verts"])) for p in h[key]]
            body["geoms"] = kept
        # RigModel.jaw_gap measures (fixed sphere - moving sphere) along the tool frame's x, which assumes the fixed jaw
        # on +x. On the mirror build it is on -x, so the two measuring spheres (no contact) swap names there; the tool
        # frame itself must stay as the station has it.
        fixed_name, moving_name = (GAP_SPHERES[::-1] if mirror else GAP_SPHERES)
        grip["geoms"].append(_sphere(f"{side}_{fixed_name}", flip(sph["fixed_in_gripper"])[0].tolist(), sph["r"]))
        jaw["geoms"].append(_sphere(f"{side}_{moving_name}", flip(sph["moving_in_jaw"])[0].tolist(), sph["r"]))
        if mirror:
            _mirror_moving_jaw(jaw)
        lo, hi = closed_rad(side), open_rad(side)
        for j in jaw["joints"]:
            if j["name"] == f"{side}_gripper":
                j["range"] = [lo, j["range"][1] if hi is None else hi]
        for k in ("range", "ctrlrange"):
            a["gripper"][k] = [lo, a["gripper"][k][1] if hi is None else hi]
        if a["site"]["body"] == f"{side}_gripper":
            a["site"]["pos"] = list(STATION_TCP[side])
    g["tcp_in_gripper"] = {s: list(v) for s, v in STATION_TCP.items()}
    g["source"] = str(g.get("source", "")) + " + Fin-Ray jaws, right arm mirrored (so101_adapter.realrun.finray)"
    return g


def rig_model():
    from harness.real.rigmodel import RigModel

    return RigModel(rig_geometry())


def twin_tool_offset(twin, arm: str) -> np.ndarray:
    """ArmKinematics.tool_offset (site frame) that puts the twin's IK point at TWIN_TOOL_POINT_M[arm] (gripper frame)."""
    import mujoco

    m = twin.model
    sid = m.site(f"{arm}_gripperframe").id
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.site_quat[sid])
    return R.reshape(3, 3).T @ (TWIN_TOOL_POINT_M[arm] - m.site_pos[sid])
