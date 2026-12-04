"""The no-network sandbox for generated programs (live_agent.capx_program runs them with this profile).

macOS: `sandbox-exec` with a profile that denies all network (localhost included, so generated code cannot
reach the station through the 8104 tunnel) and every file write outside the run folder and the system temp.
Elsewhere (the Windows laptop) there is no equivalent without privileges, so capx_program refuses unless
SO101_ALLOW_UNSANDBOXED=1 is set deliberately.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{workdir}") (subpath "/private/var/folders") (subpath "/private/tmp/so101-sandbox")
                   (literal "/dev/null") (literal "/dev/dtracehelper"))
"""


def _scratch() -> str:
    path = Path("/private/tmp/so101-sandbox") if sys.platform == "darwin" else Path(tempfile.gettempdir()) / "so101-sandbox"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)
