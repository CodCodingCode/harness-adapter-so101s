"""Real-rig pieces without any LLM call or station: the program sandbox and the Fin-Ray station model."""

import importlib.util

import numpy as np
import pytest


def _have(*modules):
    try:
        return all(importlib.util.find_spec(m) is not None for m in modules)
    except (ImportError, ValueError):
        return False


def test_sandbox_blocks_the_network(tmp_path):
    import subprocess
    import sys

    from so101_adapter.realrun.sandbox import PROFILE

    if sys.platform != "darwin":
        pytest.skip("sandbox-exec is macOS only")
    code = ("import urllib.request\ntry:\n    urllib.request.urlopen('http://127.0.0.1:8104/', timeout=2)\n"
            "    print('REACHED')\nexcept Exception as e:\n    print('blocked', type(e).__name__)\n")
    out = subprocess.run(["/usr/bin/sandbox-exec", "-p", PROFILE.format(workdir=tmp_path.resolve()),
                          sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60).stdout
    assert "REACHED" not in out and "blocked" in out


def test_finray_station_model():
    """Fin-Ray jaws replace the stock ones in the station model; the pose rows' tool point stays the station's."""
    if not _have("harness.real.rigmodel"):
        return
    from harness.real.rigmodel import RigModel

    from so101_adapter.grippers import load
    from so101_adapter.realrun import gripper

    import json
    from pathlib import Path

    import harness.real.rigmodel as rigmodel

    # the stock export explicitly: RigModel()'s default file is harness-0d's choice (their Fin-Ray file since 12-02)
    stock_g = json.loads((Path(rigmodel.__file__).resolve().parent / "rig_geometry.json").read_text())
    stock, fr = RigModel(stock_g), gripper.rig_model(prof=load("finray"))
    a = fr.arm["right"]
    names = [fr.m.geom(g).name for g in a["fingers"]]
    assert any("finray_blade_a" in n for n in names) and not any("sph_tip" in n for n in names)
    q = a["home_q"]
    for r in (stock, fr):
        r.set_q("right", q, 0.0)
        r.forward()
    # each arm's tool point is the station's (dream_kin.TCP_IN_GRIPPER): the station solves the rows with it
    for side in ("left", "right"):
        gb, sid = fr.m.body(f"{side}_gripper").id, fr.arm[side]["site"]
        fr.set_q(side, fr.arm[side]["home_q"], 0.0)
        fr.forward()
        p = fr.d.xmat[gb].reshape(3, 3).T @ (fr.d.site_xpos[sid] - fr.d.xpos[gb])
        np.testing.assert_allclose(p, load("finray").station_tcp(side), atol=1e-9)
    # the blades reach lower than the stock fingertips
    import mujoco

    def low(r):
        zs = []
        for g in r.arm["right"]["fingers"]:
            if r.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = r.m.geom_dataid[g]
                v = r.m.mesh_vert[r.m.mesh_vertadr[i]:r.m.mesh_vertadr[i] + r.m.mesh_vertnum[i]]
                zs.append((v @ r.d.geom_xmat[g].reshape(3, 3).T + r.d.geom_xpos[g])[:, 2].min())
            else:
                zs.append(r.d.geom_xpos[g][2] - r.m.geom_rbound[g])
        return min(zs)

    assert low(fr) < low(stock)
    # jaw gap: grows up to its peak near fully open (the blade then swings past it), wider than stock when open
    gap = fr.jaw_gap("right")
    peak = int(np.argmax(gap[:, 1]))
    assert peak > 40 and np.all(np.diff(gap[:peak + 1, 1]) > 0) and gap[peak, 1] > stock.jaw_gap("right")[:, 1].max()


def test_finray_closed_calibration_closes_the_gap(tmp_path, monkeypatch):
    if not _have("harness.real.rigmodel"):
        return
    import json

    from so101_adapter.grippers import load
    from so101_adapter.realrun import gripper

    prof = load("finray")
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"gripper": "finray",
                               **{s: {"closed_rad": prof.geometry()["closed_rad"]} for s in ("left", "right")}}))
    monkeypatch.setattr(gripper, "CALIBRATION", cal)
    gap = gripper.rig_model(prof=prof).jaw_gap("left")
    assert gap[0, 1] < 0.001            # gripper 0 = blades meeting


def test_finray_right_gripper_is_the_mirror_build():
    """The right gripper's jaws are the left's mirrored in gripper-frame x, at every opening; same jaw-gap table."""
    if not _have("harness.real.rigmodel"):
        return
    import mujoco

    from so101_adapter.grippers import load
    from so101_adapter.realrun import gripper

    r = gripper.rig_model(prof=load("finray"))

    def shapes(side):
        gb = r.m.body(f"{side}_gripper").id
        R, p = r.d.xmat[gb].reshape(3, 3), r.d.xpos[gb]
        out = {}
        for g in r.arm[side]["fingers"]:
            if r.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = r.m.geom_dataid[g]
                v = r.m.mesh_vert[r.m.mesh_vertadr[i]:r.m.mesh_vertadr[i] + r.m.mesh_vertnum[i]]
                out[r.m.geom(g).name.split("_", 1)[1]] = ((v @ r.d.geom_xmat[g].reshape(3, 3).T + r.d.geom_xpos[g]) - p) @ R
        return out

    for u in (0.0, 40.0, 100.0):
        for s in ("left", "right"):
            r.set_q(s, r.arm[s]["home_q"], u)
        r.forward()
        left, right = shapes("left"), shapes("right")
        assert left.keys() == right.keys()
        for k in left:
            a = np.sort(np.round(left[k] * [-1, 1, 1], 5), axis=0)
            b = np.sort(np.round(right[k], 5), axis=0)
            assert np.abs(a - b).max() < 1e-4, k
    np.testing.assert_allclose(r.jaw_gap("left"), r.jaw_gap("right"), atol=1e-6)


def test_calibration_applies_only_to_its_gripper(tmp_path, monkeypatch):
    """A servo calibration measured with one gripper is not applied to another profile."""
    import json

    from so101_adapter.grippers import load
    from so101_adapter.realrun import gripper

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"gripper": "finray", "left": {"closed_rad": -0.3}}))
    monkeypatch.setattr(gripper, "CALIBRATION", cal)
    assert gripper.closed_rad("left", load("finray")) == -0.3
    assert gripper.calibration_for(load("stock")) == {}
    assert gripper.closed_rad("left", load("stock")) == load("stock").closed_rad()
    cal.write_text(json.dumps({"left": {"closed_rad": -0.3}}))      # untagged: not assumed to be any gripper
    assert gripper.calibration_for(load("finray")) == {}
