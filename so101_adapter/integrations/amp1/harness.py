"""The ``amp1_so101`` harness: AMP's ``amp1_basic`` (same SDK, routes and server settings) plus the SO-101 notes.

AMP's harness registry only reads files under one root, so each run builds its own root: copies of AMP's
``_sdk_amp1_basic`` and ``amp1_basic`` (unchanged) and a generated ``amp1_so101`` whose manifest is
``amp1_basic``'s with its name, an extra reference doc (``so101.md``: ``embodiment.ROBOT_NOTES``) and two server
settings that differ:

- ``hide_table_height`` false: the rig's table top is the root's z = 0, and the notes say so;
- ``table_obstacle`` true: the table is a plane the planner keeps the arm above.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import ensure_amp
from .embodiment import ROBOT_NOTES

NAME = "amp1_so101"
BASE = "amp1_basic"
SDK = "_sdk_amp1_basic"
SERVER_ENV = {"hide_table_height": "false", "table_obstacle": "true"}


def build_root(dest: str | Path) -> Path:
    """A harness root at ``dest`` holding AMP's amp1_basic + SDK and amp1_so101; returns ``dest``."""
    src = ensure_amp() / "amp" / "harnesses"
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    for name in (SDK, BASE):
        shutil.copytree(src / name, dest / name, ignore=skip)
    own = dest / NAME
    own.mkdir()
    manifest = json.loads((src / BASE / "manifest.json").read_text())
    manifest["name"] = NAME
    manifest["description"] = (f"{BASE} on the two-arm SO-101 (so101_adapter.integrations.amp1): the same SDK and "
                               "routes, plus the robot's notes.")
    manifest["reference_docs"] = [f"../{SDK}/reference.md", f"../{BASE}/reference.md", "so101.md"]
    manifest["sdk_package"] = f"../{SDK}/robolab_harness"
    manifest["bootstrap"] = manifest["bootstrap"].replace(f'"{BASE}"', f'"{NAME}"')
    manifest["trace_kinds"] = {k.replace(f"harness.{BASE}.", f"harness.{NAME}."): v
                               for k, v in manifest.get("trace_kinds", {}).items()}
    manifest["server"]["env"] ={**manifest["server"]["env"], **SERVER_ENV}
    (own / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    routes = json.loads((src / BASE / "routes.json").read_text())
    routes["name"] = NAME
    (own / "routes.json").write_text(json.dumps(routes, indent=1) + "\n")
    (own / "so101.md").write_text("# This robot\n\n" + ROBOT_NOTES)
    return dest


def registry(root: str | Path):
    """AMP's Registry over a root built by build_root."""
    ensure_amp()
    from amp.harnesses.registry import Registry

    return Registry(root)
