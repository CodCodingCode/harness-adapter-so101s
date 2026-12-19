"""AMP1 (Apple's agentic manipulation policy, github.com/apple-aiml-research/ml-amp) on the two-arm SO-101.

AMP1 is three processes around one model: the agent's Python kernel (AMP's SDK, `robolab_harness`), AMP's robot
server (perception, FK/IK, previews, collision checks, the motion executor) and a *link client* per robot that
streams observations to the server and applies the joint action it answers with, one control step at a time.

This package is the SO-101 link client. AMP itself is used unchanged:

- ``embodiment``: the rig as AMP declares robots (EmbodimentSpec + RobotDescription with meshes), built from
  the calibrated twin's MuJoCo model, in AMP's robot-root frame (x forward, y left, z up, table top z = 0).
- ``twin_adapter``: an AMP ``SimAdapter`` over the twin (So101Twin), for sim episodes.

AMP's source is found at ``$SO101_AMP_SRC`` or ``robots/harness/third_party/ml-amp/src``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

AMP_SRC = Path(os.environ.get("SO101_AMP_SRC")
               or Path(__file__).resolve().parents[4] / "third_party" / "ml-amp" / "src")


def ensure_amp() -> Path:
    """Put AMP's src on sys.path; RuntimeError naming the fix when it is not there."""
    if not (AMP_SRC / "amp" / "robot_server" / "app.py").is_file():
        raise RuntimeError(f"AMP not found at {AMP_SRC} (set SO101_AMP_SRC, or clone "
                           "https://github.com/apple-aiml-research/ml-amp into robots/harness/third_party)")
    if str(AMP_SRC) not in sys.path:
        sys.path.insert(0, str(AMP_SRC))
    return AMP_SRC
