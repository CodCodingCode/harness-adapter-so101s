"""AMP1 (apple-aiml-research/ml-amp) on the SO-101 twin: the declared robot matches the twin, and one full episode
runs through AMP's own robot server, gateway, agent loop and kernel with the scripted mock model (no API spend;
the kernel runs unsandboxed here, which only the mock may do)."""

import numpy as np
import pytest

amp1 = pytest.importorskip("so101_adapter.integrations.amp1")
try:
    amp1.ensure_amp()
except RuntimeError as exc:
    pytest.skip(str(exc), allow_module_level=True)


@pytest.fixture(scope="module")
def twin_parts():
    import mujoco

    from so101_adapter.integrations.amp1 import embodiment as E
    from so101_adapter.twin import So101Twin

    twin = So101Twin(control_hz=25)
    twin.reset(seed=0)
    mujoco.mj_forward(twin.model, twin.data)
    desc, meshes = E.robot_description(twin.model, twin.data)
    spec = E.embodiment(twin.model, desc, meshes)
    yield twin, desc, meshes, spec
    twin.close()


def test_embodiment_declares_both_arms(twin_parts):
    _, desc, meshes, spec = twin_parts
    assert spec.dof == 10 and spec.action_dim == 12
    assert [a.name for a in spec.arms] == ["left", "right"]
    assert {c.name for c in spec.cameras} == {"overhead", "left_wrist", "right_wrist"}
    assert all(not c.depth for c in spec.cameras)        # the rig has no depth sensor
    for e in spec.end_effectors:
        assert (e.approach_axis, e.closing_axis) == ("x", "z")
    assert meshes and all(lk.name for lk in desc.links)


def test_amp_fk_matches_twin(twin_parts):
    from amp.geometry.embodiment.model import Embodiment
    from amp.link.robot import robot_payload

    from so101_adapter.integrations.amp1 import embodiment as E

    twin, desc, meshes, spec = twin_parts
    emb = Embodiment(spec, desc, robot_payload(desc, meshes)[1])
    rng = np.random.default_rng(1)
    for side in E.SIDES:
        k = twin.kinematics[side]
        for _ in range(10):
            q = rng.uniform(k.limits[:, 0], k.limits[:, 1])
            p, R = k.fk(q)
            T = np.asarray(emb.tcp_pose(q, f"{side}_hand"))
            assert np.allclose(T[:3, 3], (E.T_ROOT_WORLD @ np.r_[p, 1])[:3], atol=1e-6)
            assert np.allclose(T[:3, :3], E.T_ROOT_WORLD[:3, :3] @ R, atol=1e-6)


def test_harness_root_has_so101_notes(tmp_path):
    from so101_adapter.integrations.amp1 import harness as H

    reg = H.registry(H.build_root(tmp_path / "h"))
    spec = reg.load(H.NAME)
    text = reg.reference_text(spec)
    assert "SO-101" in text and "ep.ee(name)" in text
    assert spec.server.env["hide_table_height"] == "false"


def test_mock_episode_end_to_end(tmp_path):
    from so101_adapter.integrations.amp1 import runner
    from so101_adapter.integrations.amp1.mock import MockLLM
    from so101_adapter.integrations.amp1.twin_adapter import So101TwinAdapter
    from so101_adapter.twin import So101Twin

    from so101_adapter.realrun.live_agent import SIDES, START_Q_DEG

    def start_pose(tw):          # the station's start pose, as scripts/amp1_sim.py uses
        for s in SIDES:
            tw.set_arm_joints(s, np.radians(START_Q_DEG[s]), gripper=tw.rest_opening[s])

    adapter = So101TwinAdapter(So101Twin("pick_place", control_hz=25), "put the red cube on the green disk",
                               scene=start_pose)
    res = runner.run(adapter, out_dir=tmp_path / "run", sandbox="none", llm=MockLLM(), max_steps=600,
                     wall_s=300, log=lambda *_: None)
    assert not res.error, res.error
    assert res.agent_exit == 0
    assert (res.ledger_row or {}).get("end") == "finished"
    assert res.link and res.link[0]["steps"] > 50       # the lift and the gripper close both ran
    trace = (res.ep_dir / "trace" / "agent.jsonl").read_text()
    assert "dz mm" in trace and '"end_reason":"report"' in trace
