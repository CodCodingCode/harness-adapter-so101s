"""PyRUA-Lean (DAGroup-PKU/PyRUA-Lean, Apache-2.0) on the SO-101: Claude writes Python cells against `robo`.

so101_pyrua_robot.py and cell_server.py run inside the sandboxed cell process and import only pyrualean, numpy, PIL
and the standard library; the bridge side is realrun/pyrua_agent.py. PyRUA-Lean itself is used unmodified from
``PYRUALEAN_SRC`` (default: robots/harness/third_party/PyRUA-Lean/src).
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
