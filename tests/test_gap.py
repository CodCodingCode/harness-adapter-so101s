"""Graph-as-Policy (GAP) on the SO-101 twin and realrun bridge (zero LLM cost)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from so101_adapter.integrations.gap import (
    DEFAULT_WORKFLOW,
    _mock_complete_fn,
    compile_on_twin,
    run_workflow_on_twin,
)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gap_oracle_pick_place_on_twin(seed):
    wf = json.loads(DEFAULT_WORKFLOW.read_text())
    out = run_workflow_on_twin(wf, task="pick_place", seed=seed, arm="left")
    assert out["execution"].ok, out["execution"].reason
    assert out["task_success"], f"seed {seed} failed task_success"


def test_gap_compile_and_repair_loop_on_twin_mock():
    res = compile_on_twin(task="pick_place", seed=0, arm="left", max_rounds=3, complete_fn=_mock_complete_fn())
    compiled = res["compiled"]
    assert compiled.success
    assert len(compiled.rounds) == 2
    assert compiled.rounds[0].task_success is False
    assert compiled.rounds[0].execution.steps[0].exit_status == "unreachable"
    assert compiled.rounds[1].task_success is True


def test_gap_realrun_agent_and_bridge_tag(tmp_path):
    from so101_adapter.realrun.agents import MockCoder
    from so101_adapter.realrun.bridge import TAG_RE
    from so101_adapter.realrun.gap_agent import gap_agent

    m = TAG_RE.match("[gap:claude-sonnet-5-5:right:medium] 42 pick up the cube")
    assert m and m.groups()[:4] == ("gap", "claude-sonnet-5-5", "right", "medium")

    class FakeEx:
        enabled = ("right",)

        def __init__(self):
            self.moves = []
            self.lines = []
            self.done_gate = lambda: (True, "ok")

        def console(self, line):
            self.lines.append(line)

        def state(self):
            return {"right": {"commanded_tool_xyz_m": [0.1, 0.0, 0.1], "commanded_gripper": 1.0}}

        def move_tool(self, arm, x, y, z, pitch=90.0, yaw=None):
            self.moves.append(("move", arm, (x, y, z)))
            return f"done: move_tool {arm}"

        def gripper(self, arm, opening):
            self.moves.append(("grip", arm, opening))
            return f"gripper {arm} -> {opening}"

        def home(self, arm):
            self.moves.append(("home", arm))
            return f"home {arm}"

    ex = FakeEx()
    res = gap_agent(ex, "pick up the cube", MockCoder(), tmp_path, max_rounds=2)
    assert res["success"] and res["rounds"] == 1
    assert ("grip", "right", 1.0) in ex.moves and ("home", "right") in ex.moves
    assert (tmp_path / "workflow_final.json").is_file()
    assert (tmp_path / "trace_round_1.json").is_file()
