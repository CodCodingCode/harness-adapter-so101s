"""Swappable SO-101 grippers: each is a profile folder (gripper.json + STL files) in grippers/ at the repo root.

    from so101_adapter import grippers
    prof = grippers.active()            # $SO101_GRIPPER, else grippers/active.txt, else "finray"
    grippers.list_profiles()            # [(name, folder), ...]
    with grippers.installed(prof): ...  # so101_sim model builds carry these jaws (So101Twin does this itself)
    grippers.rig_model()                # the station's arm model with these jaws (the live bridge's checks)

Adding your own: grippers/README.md. Build or rebuild one with scripts/build_gripper.py.
"""

from .profile import GripperProfile, active, active_name, find, list_profiles, load
from .station import check_station, rig_geometry, rig_model
from .twin_build import installed


def rest_opening(arm: str) -> float:
    return active().rest_opening(arm)


__all__ = ["GripperProfile", "active", "active_name", "find", "list_profiles", "load", "installed",
           "rig_geometry", "rig_model", "check_station", "rest_opening"]
