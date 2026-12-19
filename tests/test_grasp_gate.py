"""The "#pg" grasp-source experiment: with require_plan_grasp, a gripper close happens only at a plan_grasp grasp."""

import numpy as np
import pytest

from test_move_sequence import _have, ex  # noqa: F401  (fixture: executor + fake station)

pytestmark = pytest.mark.skipif(not _have("harness.real.rigmodel", "mujoco"), reason="needs the station model")


def _tool(e, arm):
    return np.asarray(e.twin.kinematics[arm].fk(e.q[arm])[0], float)


def test_gate_off_by_default(ex):  # noqa: F811
    ex.gripper("left", 0.5)
    assert not ex.gripper("left", 0.0).startswith("REFUSED")
    assert ex.grasp_gate_log == []


def test_close_refused_without_plan_grasp(ex):  # noqa: F811
    ex.require_plan_grasp = True
    ex.gripper("left", 0.5)
    out = ex.gripper("left", 0.0)
    assert out.startswith("REFUSED") and "call plan_grasp first" in out
    assert ex.g["left"] == pytest.approx(0.5)               # nothing moved
    assert ex.gripper("left", 0.8).startswith("REFUSED") is False   # opening is never gated


def test_close_allowed_only_near_a_planned_grasp(ex):  # noqa: F811
    ex.require_plan_grasp = True
    ex.gripper("left", 0.5)
    p = _tool(ex, "left")
    ex.planned_grasps["left"] = [{"position": (p + [0.05, 0, 0]).tolist(), "arm": "left", "source": "graspnet"}]
    far = ex.gripper("left", 0.0)
    assert far.startswith("REFUSED") and "5.0 cm" in far
    ex.planned_grasps["left"].append({"position": (p + [0.01, 0, 0]).tolist(), "arm": "left", "source": "top_down"})
    assert not ex.gripper("left", 0.0).startswith("REFUSED")
    assert [(r["allowed"], r["source"]) for r in ex.grasp_gate_log] == [(False, "graspnet"), (True, "top_down")]


def test_gripper_arms_is_gated_too(ex):  # noqa: F811
    ex.require_plan_grasp = True
    ex.gripper_arms(0.5, 0.5)
    before, n = dict(ex.g), len(ex.log)
    assert ex.gripper_arms(0.0, 0.5).startswith("REFUSED")
    assert ex.g == before and len(ex.log) == n               # nothing queued


def test_bridge_strips_the_prefix():
    from so101_adapter.realrun.bridge import PG_PREFIX

    task = "#pg pick up the red cube"
    assert task.split(" ", 1)[0] == PG_PREFIX
    assert "#pgx cube".split(" ", 1)[0] != PG_PREFIX
