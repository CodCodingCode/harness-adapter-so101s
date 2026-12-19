"""The real arms' gripper, for the live bridge: whichever gripper profile is active (so101_adapter.grippers).

The station model (harness-0d's ``rig_geometry.json``) and the twin (``robots/sim/so101_sim``) describe the stock
jaws. Neither file is edited here. This module gives the live executor:

- ``rig_geometry()`` / ``rig_model()``: the station geometry with each arm's jaws replaced by the active profile's
  hulls (its ``geometry.json``), the gripper range measured on the real servos (gripper_calibration.json, when it was
  measured with this profile) and the profile's station tool point. Mirror-build arms (the profile's
  ``mirror_arms``) are mirrored there.
- ``twin_tool_offset()``: how far the twin's IK point moves to the profile's twin tool point.

The tool point in the pose rows sent to the station must be the station's own TCP_IN_GRIPPER (dream_kin.py on the
station, one per arm), because the station solves those poses back into joints. ``rig_model`` refuses a profile whose
tool point differs from what the station is recorded as running (station_gripper.json).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Per arm servo calibration, written after station/gripper_calib.py: {"gripper": "<profile>", "left": {...}, ...}
CALIBRATION = HERE / "gripper_calibration.json"


def calibration() -> dict:
    """The calibration file as is: per arm {"closed_rad", "open_rad", ...}, plus the profile it was measured with."""
    return json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}


def calibration_for(prof) -> dict:
    """Per arm {"closed_rad", "open_rad"} if the calibration was measured with this profile, else {} (the profile's
    own range is used)."""
    cal = calibration()
    if cal.get("gripper") != prof.name:
        return {}
    return {k: v for k, v in cal.items() if k in ("left", "right")}


def closed_rad(side: str, prof=None) -> float:
    from ..grippers import active

    prof = prof or active()
    return float(calibration_for(prof).get(side, {}).get("closed_rad", prof.closed_rad()))


def open_rad(side: str, prof=None) -> float | None:
    from ..grippers import active

    prof = prof or active()
    v = calibration_for(prof).get(side, {}).get("open_rad", prof.open_rad())
    return None if v is None else float(v)


def rig_geometry(base: dict | None = None, prof=None) -> dict:
    """The station geometry with ``prof``'s jaws (default: the ACTIVE profile), a copy. ``base`` defaults to
    harness-0d's STOCK export, rig_geometry.json. Generic code: so101_adapter.grippers.station."""
    from ..grippers import active
    from ..grippers.station import rig_geometry as generic

    prof = prof or active()
    return generic(prof, base, calibration_for(prof))


def rig_model(check_station: bool = True, prof=None):
    """The station's arm model with the active gripper, for the live bridge. ``check_station``: refuse when the
    station is set up for another gripper's tool point (realrun/station_gripper.json)."""
    from harness.real.rigmodel import RigModel

    from ..grippers import active
    from ..grippers.station import check_station as check

    prof = prof or active()
    if check_station:
        check(prof)
    return RigModel(rig_geometry(prof=prof))


def twin_tool_offset(twin, arm: str, prof=None) -> np.ndarray:
    """ArmKinematics.tool_offset (site frame) that puts the twin's IK point at the profile's station-matching twin
    tool point (gripper frame). Zero when the profile keeps the twin's own point."""
    import mujoco

    from ..grippers import active

    point = (prof or active()).twin_tool_point(arm)
    m = twin.model
    sid = m.site(f"{arm}_gripperframe").id
    if point is None:
        return np.zeros(3)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.site_quat[sid])
    return R.reshape(3, 3).T @ (np.asarray(point, float) - m.site_pos[sid])
