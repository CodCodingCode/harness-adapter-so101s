"""Find and import the calibrated SO-101 twin (robots/sim/so101_sim) without copying it.

The twin is the single source of truth for the rig: camera calibration, servo dynamics, joint
offsets. Importing it in place means a recalibration there reaches every harness here.

Lookup order: $SO101_SIM_ROOT (the folder that CONTAINS `so101_sim/`), then
<this repo>/../../sim (the layout under ~/Downloads/whatif/robots), then an already importable
`so101_sim`.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_CANDIDATES = (
    os.environ.get("SO101_SIM_ROOT"),
    str(_REPO.parent.parent / "sim"),
)


def sim_root() -> Path | None:
    for candidate in _CANDIDATES:
        if candidate and (Path(candidate) / "so101_sim" / "__init__.py").is_file():
            return Path(candidate).resolve()
    return None


def import_so101_sim():
    """Return the `so101_sim` package, adding its parent folder to sys.path if needed."""
    root = sim_root()
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        return importlib.import_module("so101_sim")
    except ImportError as exc:
        raise ImportError(
            "so101_sim (the calibrated SO-101 twin) was not found. Set SO101_SIM_ROOT to the folder "
            "that contains so101_sim/ (on the Mac: ~/Downloads/whatif/robots/sim)."
        ) from exc
