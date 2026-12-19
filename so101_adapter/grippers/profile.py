"""Gripper profiles: which jaws the arms carry, as data instead of code.

A profile is a folder with a ``gripper.json`` (format: grippers/README.md). The active one comes from, in order:

1. ``$SO101_GRIPPER``: a profile name or a path to a profile folder
2. the first line of ``grippers/active.txt`` in this repo
3. ``finray`` (the rig's grippers since 2026-12-02)

Profiles are searched in ``$SO101_GRIPPERS_DIR`` (os.pathsep-separated), then in this repo's ``grippers/``.

Builders:

* ``stock``          the twin's own jaws (so101_sim), the station's stock model
* ``stl``            your STL parts (the generic one): run scripts/build_gripper.py on the folder once, and again
                     after any change to the STLs or gripper.json; it writes build/geometry.json and the collision
                     pieces both the twin and the station model use
* ``pi_sim``         a gripper registered in the sim repo, with its blades' contact pads (``"assets"``: that
                     repo's asset folder for it; see pi_sim.py). Its station hulls are a ``geometry.json`` the
                     profile ships, built by a script in the profile folder (grippers/finray/build_geometry.py)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BUILTIN_DIR = REPO / "grippers"
ACTIVE_FILE = BUILTIN_DIR / "active.txt"
DEFAULT = "finray"
SIDES = ("left", "right")
_M = np.diag([-1.0, 1.0, 1.0])                    # the mirror build: x -> -x in the gripper frame

# The stock jaws' tool points (gripper body frame, m): the station's (person-confirmed, between the closed
# fingertips) and the twin's gripperframe site (between the open jaws).
STOCK_STATION_TCP = (-0.0066, -0.0002, -0.0996)
STOCK_CLOSED_RAD = -0.174533                      # the stock servo limit (station model's gripper 0)


def search_dirs() -> list[Path]:
    extra = [Path(p).expanduser() for p in os.environ.get("SO101_GRIPPERS_DIR", "").split(os.pathsep) if p]
    return extra + [BUILTIN_DIR]


def active_name() -> str:
    env = os.environ.get("SO101_GRIPPER", "").strip()
    if env:
        return env
    if ACTIVE_FILE.exists():
        for line in ACTIVE_FILE.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                return line
    return DEFAULT


def find(name_or_path: str) -> Path:
    p = Path(name_or_path).expanduser()
    if (p / "gripper.json").is_file():
        return p.resolve()
    for d in search_dirs():
        if (d / name_or_path / "gripper.json").is_file():
            return (d / name_or_path).resolve()
    known = ", ".join(sorted(n for n, _ in list_profiles())) or "none"
    raise FileNotFoundError(f"no gripper profile {name_or_path!r} (a folder with gripper.json in "
                            f"{', '.join(map(str, search_dirs()))}); known: {known}")


def list_profiles() -> list[tuple[str, Path]]:
    seen, out = set(), []
    for d in search_dirs():
        if d.is_dir():
            for g in sorted(d.glob("*/gripper.json")):
                if g.parent.name not in seen:
                    seen.add(g.parent.name)
                    out.append((g.parent.name, g.parent))
    return out


def _vec3(v, what: str) -> np.ndarray:
    a = np.asarray(v, float)
    if a.shape != (3,):
        raise ValueError(f"{what}: expected [x, y, z], got {v!r}")
    return a


@dataclass
class GripperProfile:
    name: str
    root: Path
    spec: dict
    builder: str
    mirror_arms: frozenset = field(default_factory=frozenset)

    # ------------------------------------------------------------------ files
    def path(self, rel: str | None) -> Path | None:
        if rel is None:
            return None
        rel = os.path.expandvars(str(rel))
        p = Path(rel).expanduser()
        return p if p.is_absolute() else (self.root / p).resolve()

    @property
    def build_dir(self) -> Path:
        return self.root / "build"

    @property
    def geometry_file(self) -> Path | None:
        if self.builder == "stock":
            return None
        if self.builder == "stl":
            return self.build_dir / "geometry.json"
        return self.path(self.spec.get("geometry"))

    def geometry(self) -> dict | None:
        """The built geometry (hulls, tool points, closing angle), or None for the stock jaws."""
        f = self.geometry_file
        if f is None:
            return None
        if not f.exists():
            raise FileNotFoundError(f"gripper {self.name!r} is not built yet: run\n"
                                    f"    python scripts/build_gripper.py {self.root}")
        return _read_json(str(f), f.stat().st_mtime)

    # ------------------------------------------------------------------ per arm
    def mirrored(self, side: str) -> bool:
        return side in self.mirror_arms

    def _per_arm(self, v, side: str) -> np.ndarray:
        v = np.asarray(v, float)
        return _M @ v if self.mirrored(side) else v

    def closed_rad(self) -> float:
        if self.spec.get("closed_rad") is not None:
            return float(self.spec["closed_rad"])
        g = self.geometry()
        return STOCK_CLOSED_RAD if g is None else float(g["closed_rad"])

    def open_rad(self) -> float | None:
        v = self.spec.get("open_rad")
        return None if v is None else float(v)

    def station_tcp(self, side: str) -> np.ndarray:
        """The tool point the station solves pose rows with (its dream_kin TCP_IN_GRIPPER), this arm."""
        tp = self.spec.get("tool_point", {}) or {}
        if tp.get("station") is not None:
            return self._per_arm(_vec3(tp["station"], "tool_point.station"), side)
        g = self.geometry()
        return self._per_arm(STOCK_STATION_TCP if g is None else g["tcp_in_gripper"], side)

    def twin_tool_point(self, side: str) -> np.ndarray | None:
        """The twin's IK point (gripperframe site position), this arm; None keeps the twin's own."""
        tp = self.spec.get("tool_point", {}) or {}
        if tp.get("twin") is not None:
            return self._per_arm(_vec3(tp["twin"], "tool_point.twin"), side)
        g = self.geometry()
        if g is None or g.get("twin_tool_point") is None:
            return None
        return self._per_arm(g["twin_tool_point"], side)

    def rest_opening(self, side: str) -> float:
        """Where the twin leaves this arm's gripper when idle (0 closed .. 1 open)."""
        r = self.spec.get("rest_opening", {}) or {}
        if side in r:
            return float(r[side])
        return float(r.get("mirrored" if self.mirrored(side) else "default", 1.0))

    def replaces(self, on: str) -> bool:
        """A profile replaces both stock jaws; to keep one, list it as a part (mesh "stock:fixed" / "stock:moving")."""
        return self.builder != "stock"

    # ------------------------------------------------------------------ parts (builder "stl")
    def parts(self):
        from . import geometry as G

        out = []
        for i, p in enumerate(self.spec.get("parts", [])):
            on = p.get("on")
            if on not in ("fixed", "moving"):
                raise ValueError(f"{self.name}: parts[{i}].on must be 'fixed' or 'moving'")
            if str(p["mesh"]).startswith("stock:"):        # the stock part, e.g. to add fingertips to it
                stock_on = str(p["mesh"]).split(":", 1)[1]
                if stock_on not in G.STOCK_MESH:
                    raise ValueError(f"{self.name}: parts[{i}].mesh must be stock:fixed or stock:moving")
                mesh = G.stock_arm()["assets"] / f"{G.STOCK_MESH[stock_on][0]}.stl"
            else:
                mesh = self.path(p["mesh"])
            if not mesh.exists():
                raise FileNotFoundError(f"{self.name}: parts[{i}] mesh {mesh} not found")
            frame = p.get("frame", "stock_mesh")
            own = G.Pose(np.asarray(p.get("pos", (0, 0, 0)), float), np.asarray(p.get("quat", (1, 0, 0, 0)), float))
            if frame == "stock_mesh":
                pose = G.stock_mesh_pose(on) * own
            elif frame == "body":
                pose = own
            else:
                raise ValueError(f"{self.name}: parts[{i}].frame must be 'stock_mesh' or 'body'")
            units = p.get("units", self.spec.get("units", "auto"))
            scale = G.file_scale(units, float(np.ptp(np.asarray(G.load_mesh(mesh).vertices), 0).max()))
            coll = p.get("collision", "auto")
            if isinstance(coll, list):
                coll = [str(self.path(c)) for c in coll]
            out.append(G.Part(name=p.get("name", mesh.stem), on=on, mesh=mesh, scale=scale, pose=pose,
                              finger=bool(p.get("finger", True)), collision=coll, hulls=int(p.get("hulls", 6)),
                              rgba=tuple(p.get("rgba", (0.15, 0.15, 0.16, 1.0))), friction=p.get("friction")))
        if not out:
            raise ValueError(f"{self.name}: no parts")
        return out


@lru_cache(maxsize=16)
def _read_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text())


def load(name_or_path: str | None = None) -> GripperProfile:
    root = find(name_or_path or active_name())
    spec = json.loads((root / "gripper.json").read_text())
    builder = spec.get("builder", "stl")
    if builder not in ("stock", "stl", "pi_sim"):
        raise ValueError(f"{root / 'gripper.json'}: builder must be stock, stl or pi_sim, not {builder!r}")
    mirror = frozenset(spec.get("mirror_arms", []))
    if not mirror <= set(SIDES):
        raise ValueError(f"{root / 'gripper.json'}: mirror_arms must name left / right")
    prof = GripperProfile(spec.get("name", root.name), root, spec, builder, mirror)
    if "replace" in spec:
        raise ValueError(f"{root / 'gripper.json'}: 'replace' is not supported; a profile replaces both jaws. To keep a "
                         "stock jaw, add it as a part with mesh \"stock:fixed\" or \"stock:moving\"")
    if mirror and builder == "stock":
        raise ValueError(f"{prof.name}: the stock profile cannot be mirrored")
    return prof


def active() -> GripperProfile:
    return load(active_name())
