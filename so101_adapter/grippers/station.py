"""The station's arm model (harness-0d's rig_geometry.json, the stock jaws) with a gripper profile's jaws on it.

The bridge checks every pose row against this model (table, objects, the other arm) and measures the jaw gap with it,
so it must match what is on the real arms. ``rig_geometry`` replaces each replaced jaw's shapes with the profile's
convex hulls (built geometry), mirrors the moving jaw on a mirror-build arm, sets the gripper's range and the tool
point the station solves pose rows with.

The station itself (C:\\robot\\real) has its own copy of the tool point (dream_kin.TCP_IN_GRIPPER) and of the hulls
(its table backstop). Those are deployed by hand: ``check_station`` refuses a live model whose gripper differs from
the one recorded as deployed (realrun/station_gripper.json).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .geometry import mat_to_quat, quat_to_mat
from .profile import SIDES, GripperProfile, active

_M = np.diag([-1.0, 1.0, 1.0])
GAP_SPHERES = ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")
DEPLOYED_FILE = Path(__file__).resolve().parents[1] / "realrun" / "station_gripper.json"


def stock_geometry() -> dict:
    import harness.real.rigmodel as rigmodel

    stock = getattr(rigmodel, "STOCK_GEOMETRY_PATH", Path(rigmodel.__file__).resolve().parent / "rig_geometry.json")
    return json.loads(Path(stock).read_text())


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


def _mirror_moving_jaw(jaw: dict) -> None:
    """Mirror the moving-jaw body in its parent's x: pos -> M pos, R -> M R M, hinge axis -> -M a."""
    R = quat_to_mat(jaw["quat"])
    jaw["pos"] = (_M @ np.asarray(jaw["pos"], float)).tolist()
    jaw["quat"] = mat_to_quat(_M @ R @ _M).tolist()
    for j in jaw["joints"]:
        j["axis"] = (-(_M @ np.asarray(j["axis"], float))).tolist()
        j["pos"] = (_M @ np.asarray(j["pos"], float)).tolist()


def rig_geometry(prof: GripperProfile | None = None, base: dict | None = None, calibration: dict | None = None) -> dict:
    """A copy of the stock station geometry with ``prof``'s jaws (default: the active profile).

    ``calibration``: per arm {"closed_rad", "open_rad"} measured on the real servos; overrides the profile's range."""
    prof = prof or active()
    base = stock_geometry() if base is None else base
    g = copy.deepcopy(base)
    geo = prof.geometry()
    calibration = calibration or {}
    for side, a in g["arms"].items():
        grip = _find(a["tree"], f"{side}_gripper")
        jaw = _find(a["tree"], f"{side}_moving_jaw_so101_v1")
        if grip is None or jaw is None:
            raise ValueError(f"{side}: no gripper / moving jaw body in the station geometry")
        if geo is not None:
            if any(f"_jaw_{prof.name}_" in (gd.get("name") or "") for b in (grip, jaw) for gd in b["geoms"]):
                raise ValueError(f"the base geometry already has the {prof.name} jaws: pass the stock geometry")
            mirror = prof.mirrored(side)
            flip = (lambda v: np.asarray(v, float).reshape(-1, 3) @ _M) if mirror else \
                (lambda v: np.asarray(v, float).reshape(-1, 3))                         # noqa: E731
            for body, key in ((grip, "fixed"), (jaw, "moving")):
                new = [_mesh_geom(f"{side}_{key}_jaw_{prof.name}_{p['name']}", flip(p["verts"])) for p in geo[key]]
                if prof.replaces(key):
                    body["geoms"] = [gd for gd in body["geoms"] if not _is_stock_jaw(gd, side, body["name"])]
                # names contain "<side>_fixed_jaw" / "jaw" so RigModel counts them as fingers (table and gap checks)
                body["geoms"] += new
            if prof.replaces("fixed") and prof.replaces("moving") and geo.get("gap_spheres"):
                # RigModel.jaw_gap measures (fixed - moving sphere) along the tool frame's x, which assumes the fixed
                # jaw on +x. On a mirror build it is on -x, so the two spheres swap names there.
                sph = geo["gap_spheres"]
                fixed_name, moving_name = (GAP_SPHERES[::-1] if mirror else GAP_SPHERES)
                grip["geoms"].append(_sphere(f"{side}_{fixed_name}", flip(sph["fixed_in_gripper"])[0].tolist(),
                                             sph["r"]))
                jaw["geoms"].append(_sphere(f"{side}_{moving_name}", flip(sph["moving_in_jaw"])[0].tolist(), sph["r"]))
            if mirror:
                _mirror_moving_jaw(jaw)
        cal = calibration.get(side, {})
        lo = float(cal.get("closed_rad", prof.closed_rad()))
        hi = cal.get("open_rad", prof.open_rad())
        for j in jaw["joints"]:
            if j["name"] == f"{side}_gripper":
                j["range"] = [lo, j["range"][1] if hi is None else float(hi)]
        for k in ("range", "ctrlrange"):
            a["gripper"][k] = [lo, a["gripper"][k][1] if hi is None else float(hi)]
        if a["site"]["body"] == f"{side}_gripper":
            a["site"]["pos"] = prof.station_tcp(side).tolist()
    g["tcp_in_gripper"] = {s: prof.station_tcp(s).tolist() for s in SIDES}
    g["gripper_profile"] = prof.name
    g["source"] = str(g.get("source", "")) + f" + gripper profile {prof.name} (so101_adapter.grippers)"
    return g


def rig_model(prof: GripperProfile | None = None, calibration: dict | None = None):
    from harness.real.rigmodel import RigModel

    return RigModel(rig_geometry(prof, calibration=calibration))


def deployed() -> dict:
    return json.loads(DEPLOYED_FILE.read_text()) if DEPLOYED_FILE.exists() else {}


def check_station(prof: GripperProfile | None = None) -> None:
    """Refuse when the station runs a different gripper's tool point than ``prof``: every pose row would land off."""
    prof = prof or active()
    dep = deployed()
    if not dep:
        raise RuntimeError(f"{DEPLOYED_FILE} is missing: record which gripper the station is set up for")
    tcp = dep.get("tcp_in_gripper", {})
    for s in SIDES:
        if s in tcp and np.linalg.norm(np.asarray(tcp[s], float) - prof.station_tcp(s)) > 5e-4:
            raise RuntimeError(
                f"gripper profile {prof.name!r} puts the {s} tool point at {np.round(prof.station_tcp(s) * 1000, 1)} "
                f"mm, but the station is set up for {dep.get('gripper')!r} ({np.round(np.asarray(tcp[s]) * 1000, 1)} "
                f"mm, {DEPLOYED_FILE.name}). Deploy the new tool point (dream_kin.TCP_IN_GRIPPER) and hulls to the "
                "station first, then update that file; or select the deployed gripper (SO101_GRIPPER).")
