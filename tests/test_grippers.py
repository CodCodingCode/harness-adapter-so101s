"""Gripper profiles: selection, the generic STL build (twin + station model), the mirror build, the station guard."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from so101_adapter import grippers
from so101_adapter.grippers import geometry as G
from so101_adapter.grippers.profile import BUILTIN_DIR, load

ROOT = Path(__file__).resolve().parents[1]
FINRAY_STL = ROOT.parent.parent / "so101" / "sim" / "pi_sim_so101" / "pi_sim" / "assets" / "finray_gripper"


def _build_script():
    spec = importlib.util.spec_from_file_location("build_gripper", ROOT / "scripts" / "build_gripper.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _harness_real():
    pytest.importorskip("harness.real.rigmodel")


def test_selection_order(monkeypatch, tmp_path):
    monkeypatch.delenv("SO101_GRIPPER", raising=False)
    assert grippers.active_name() in {n for n, _ in grippers.list_profiles()}
    monkeypatch.setenv("SO101_GRIPPER", "stock")
    assert grippers.active().builder == "stock"
    monkeypatch.setenv("SO101_GRIPPER", str(BUILTIN_DIR / "example_long_fingers"))
    assert grippers.active().name == "example_long_fingers"
    monkeypatch.setenv("SO101_GRIPPER", "no_such_gripper")
    with pytest.raises(FileNotFoundError, match="known:"):
        grippers.active()


def test_finray_profile_matches_the_old_constants():
    p = load("finray")
    np.testing.assert_allclose(p.station_tcp("left"), [-0.0141, 0.0001, -0.1036])
    np.testing.assert_allclose(p.station_tcp("right"), [0.0141, 0.0001, -0.1036])      # mirror build
    np.testing.assert_allclose(p.twin_tool_point("right"), [-0.0058, -0.00022, -0.10213])
    assert p.rest_opening("right") == 0.25 and p.rest_opening("left") == 1.0
    assert p.closed_rad() == pytest.approx(-0.283)


def test_bad_profiles(tmp_path):
    d = tmp_path / "g"
    d.mkdir()
    (d / "gripper.json").write_text(json.dumps({"builder": "stl", "replace": ["fixed"], "parts": []}))
    with pytest.raises(ValueError, match="replace"):
        load(str(d))
    (d / "gripper.json").write_text(json.dumps({"builder": "stl", "parts": [{"on": "middle", "mesh": "x.stl"}]}))
    with pytest.raises(ValueError, match="fixed' or 'moving"):
        load(str(d)).parts()


@pytest.mark.skipif(not FINRAY_STL.exists(), reason="the sim repo's Fin-Ray meshes are not here")
def test_generic_measurement_reproduces_finray():
    """The STL route, fed the Fin-Ray meshes, finds what was measured by hand for the real rig."""
    parts = [G.Part(f"{on}_jaw", on, FINRAY_STL / f"{on}_jaw.stl", 1.0, G.stock_mesh_pose(on), finger=False,
                    collision="none") for on in ("fixed", "moving")]
    parts += [G.Part(f.stem, on, f, 1.0, G.stock_mesh_pose(on), collision="none")
              for on in ("fixed", "moving") for f in sorted(FINRAY_STL.glob(f"{on}_blade_*_*.stl"))]
    for p in parts:
        G.prepare(p)
    r = G.analyze(parts)
    assert r["closed_rad"] == pytest.approx(-0.283, abs=0.015)
    np.testing.assert_allclose(r["tcp_in_gripper"], [-0.0141, 0.0001, -0.1036], atol=0.0006)
    np.testing.assert_allclose(r["twin_tool_point"], [0.0058, -0.00022, -0.10213], atol=0.0005)


@pytest.fixture(scope="module")
def mirrored_example(tmp_path_factory):
    """The example profile, built, as a mirror build on the right arm."""
    d = tmp_path_factory.mktemp("grippers") / "example_mirrored"
    shutil.copytree(BUILTIN_DIR / "example_long_fingers", d, ignore=shutil.ignore_patterns("build"))
    spec = json.loads((d / "gripper.json").read_text())
    spec.update(name="example_mirrored", mirror_arms=["right"])
    (d / "gripper.json").write_text(json.dumps(spec))
    prof = load(str(d))
    _build_script().build(prof)
    return prof


def test_example_build(mirrored_example):
    g = mirrored_example.geometry()
    assert g["closed_rad"] == pytest.approx(G.stock_faces()["closed"], abs=0.02)
    assert g["tcp_in_gripper"][2] == pytest.approx(-0.0996 - 0.015, abs=0.0015)       # 15 mm longer fingers
    assert all((mirrored_example.build_dir / f).exists() for fs in g["pieces"].values() for f in fs)
    l, r = mirrored_example.station_tcp("left"), mirrored_example.station_tcp("right")
    np.testing.assert_allclose(r, l * [-1, 1, 1])


def test_example_in_the_twin(mirrored_example, monkeypatch):
    monkeypatch.setenv("SO101_GRIPPER", str(mirrored_example.root))
    from so101_adapter.twin import HOME_Q, So101Twin

    twin = So101Twin("pick_place")
    try:
        m = twin.model
        meshes = [m.mesh(i).name for i in range(m.nmesh)]
        assert any("example_mirrored_fixed_pad" in n for n in meshes)
        assert any(n.endswith("_mirrored") and "example_mirrored" in n for n in meshes)   # right arm reflected
        geom_meshes = [m.mesh(m.geom_dataid[i]).name for i in range(m.ngeom) if m.geom_dataid[i] >= 0
                       and m.geom_type[i] == 7]
        assert not any("_coacd_" in n for n in geom_meshes + meshes)                       # stock collision gone
        for arm in ("left", "right"):
            lo = m.jnt_range[m.joint(f"{arm}_gripper").id][0]
            assert lo == pytest.approx(mirrored_example.closed_rad())
            np.testing.assert_allclose(m.site_pos[m.site(f"{arm}_gripperframe").id],
                                       mirrored_example.twin_tool_point(arm), atol=1e-6)
            assert twin.jaw_collisions(arm, HOME_Q, 0.0) == []
    finally:
        twin.close()


def test_example_in_the_station_model(mirrored_example):
    _harness_real()
    rm = grippers.rig_model(mirrored_example)
    for side in ("left", "right"):
        np.testing.assert_allclose(rm.tcp_in_gripper(side), mirrored_example.station_tcp(side), atol=1e-6)
        t = rm.jaw_gap(side)
        assert t[0, 1] < 0.002 and t[-1, 1] > 0.05          # closes to ~0, opens wide, on both builds


def test_station_guard_refuses_another_gripper(mirrored_example):
    grippers.check_station(load("finray"))                     # what the station is set up for
    with pytest.raises(RuntimeError, match="station is set up for 'finray'"):
        grippers.check_station(mirrored_example)
