"""Make this example's two fingertip pads (STL, mm, in the body frames): 15 mm extensions below the stock fingertips,
4 mm thick, 14 mm wide, flush with each finger's inner face. A real gripper's STLs come from CAD instead.

    .venv/bin/python grippers/example_long_fingers/make_stls.py
"""

from pathlib import Path
import sys

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_adapter.grippers import geometry as G  # noqa: E402

HERE = Path(__file__).resolve().parent
EXTEND, THICK, WIDE, OVERLAP = 0.015, 0.004, 0.014, 0.003

s = G.stock_faces()
z0, z1 = s["z_end"] - EXTEND, s["z_end"] + OVERLAP
y0, y1 = s["y"] - WIDE / 2, s["y"] + WIDE / 2
side = s["side"]                                    # the moving finger's side of the fixed one, along x
fixed = trimesh.creation.box(bounds=[[s["x_fixed"] - side * THICK if side < 0 else s["x_fixed"] - THICK, y0, z0],
                                     [s["x_fixed"] if side > 0 else s["x_fixed"] + THICK, y1, z1]])
mov_g = trimesh.creation.box(bounds=[[s["x_moving"] if side > 0 else s["x_moving"] - THICK, y0, z0],
                                     [s["x_moving"] + THICK if side > 0 else s["x_moving"], y1, z1]])
moving = trimesh.Trimesh(G.gripper_to_moving(mov_g.vertices, s["closed"]), mov_g.faces)   # into the jaw's frame
for name, m in (("fixed_pad", fixed), ("moving_pad", moving)):
    m.apply_scale(1000.0)                            # CAD exports are usually mm
    m.export(str(HERE / f"{name}.stl"))
    print(f"wrote {HERE / name}.stl")
