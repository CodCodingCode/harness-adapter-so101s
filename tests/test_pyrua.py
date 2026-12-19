"""PyRUA-Lean on the SO-101: prompt, sandboxed cell session, robot calls over the pipe, the agent loop (mock coder,
fake executor: no station, no API spend)."""

import json
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="the cell sandbox under test is macOS sandbox-exec")

pyrua = pytest.importorskip("so101_adapter.realrun.pyrua_agent")


class FakeEx:
    """Just enough of RealExecutor: commanded state, motions that log, frames."""

    enabled = ("left", "right")

    def __init__(self):
        self.pos = {"left": [-0.1, -0.05, 0.1], "right": [0.1, -0.05, 0.1]}
        self.grip = {"left": 1.0, "right": 1.0}
        self.moves = []
        self.lines = []

    def console(self, line):
        self.lines.append(line)

    def state(self):
        return {a: {"commanded_tool_xyz_m": list(self.pos[a]), "approach_axis": [0, 0, -1],
                    "commanded_gripper": self.grip[a], "enabled": True, "measured_tool_xyz_m": list(self.pos[a]),
                    "measured_gripper": self.grip[a]} for a in self.pos}

    def frames(self):
        return {c: np.full((480, 640, 3), 90, np.uint8) for c in ("overhead", "left_wrist", "right_wrist")}

    def move_tool(self, arm, x, y, z, pitch=90.0, yaw=None, tip="center"):
        if z < 0:
            return "REFUSED move_tool: into the table. Nothing moved."
        self.pos[arm] = [x, y, z]
        self.moves.append(("move", arm, (x, y, z)))
        return f"done: move_tool {arm} -> {[x, y, z]}"

    def gripper(self, arm, opening):
        self.grip[arm] = opening
        self.moves.append(("grip", arm, opening))
        return f"gripper {arm} -> {opening:.2f}"

    def home(self, arm):
        self.moves.append(("home", arm))
        return f"home {arm}"


def test_system_prompt_is_the_repo_contract_for_the_real_robot():
    s = pyrua.system_prompt(40, 1800)
    assert "python(code)" in s and "robo.move_to(" in s and "robo.show(" in s
    assert "simulator" not in s and "benchmark" not in s
    assert "30 minutes" in s and "Images are NOT attached automatically" in s
    names = [t["name"] for t in pyrua.tool_specs()]
    assert names == ["python", "finish"]


def _session(tmp_path, ex=None):
    ex = ex or FakeEx()
    return ex, pyrua.CellSession(pyrua.Dispatcher(ex), tmp_path, task="t", max_cells=10)


def test_cells_persist_and_reach_the_robot_only_through_the_pipe(tmp_path):
    ex, s = _session(tmp_path)
    try:
        assert "exception" not in s.tool("python", {"code": "x = 41"})["result"]
        r = s.tool("python", {"code": "m = robo.move_to('right', (0.12, -0.04, 0.08), yaw=10)\n"
                                       "print(x + 1, m.ok, m.reached)"})["result"]
        assert r["stdout"].split() == ["42", "True", "True"]
        assert ex.moves == [("move", "right", (0.12, -0.04, 0.08))]
        assert r["moved"] is True and r["primitive_calls"][0]["tool"] == "move_to"
        refused = s.tool("python", {"code": "m = robo.move_to('right', (0.1, 0.0, -0.01))\nprint(m.ok, m.message)"})
        assert refused["result"]["stdout"].startswith("False REFUSED")
    finally:
        s.close()


def test_images_only_on_request(tmp_path):
    _, s = _session(tmp_path)
    try:
        assert s.tool("python", {"code": "robo.move_to('left', (-0.1, -0.02, 0.1))"})["images"] == []
        shown = s.tool("python", {"code": "robo.show('overhead')\ndisplay(robo.image('right_wrist')[:100, :100])"})
        assert len(shown["images"]) == 2
    finally:
        s.close()


def test_pyrua_guards_stay_on(tmp_path):
    _, s = _session(tmp_path)
    try:
        for code in ("import os", "import socket", "open('/etc/hosts').read()", "robo.__globals__"):
            r = s.tool("python", {"code": code})["result"]
            assert r.get("exception"), code
    finally:
        s.close()


def test_silent_cell_restarts_the_session(tmp_path, monkeypatch):
    monkeypatch.setattr(pyrua, "CELL_SILENCE_S", 2.0)
    _, s = _session(tmp_path)
    try:
        s.tool("python", {"code": "y = 1"})
        r = s.tool("python", {"code": "while True:\n    pass"})["result"]
        assert "RESTARTED" in r["error"]
        assert "NameError" in s.tool("python", {"code": "print(y)"})["result"]["exception"]
    finally:
        s.close()


def test_agent_loop_with_the_mock_coder(tmp_path):
    from so101_adapter.realrun.agents import MockCoder

    ex = FakeEx()
    res = pyrua.pyrua_agent(ex, "pick up the cube", MockCoder(), tmp_path, max_cells=5)
    assert res["success"] and res["cells"] == 2 and res["summary"] == "mock script finished"
    assert ("home", "right") in ex.moves and ("grip", "right", 0.3) in ex.moves
    turns = [json.loads(l) for l in (tmp_path / "pyrua_turns.jsonl").read_text().splitlines()]
    assert turns[0]["images"] == 1 and turns[1]["images"] == 0        # only the cell that called show()
    assert (tmp_path / "cells" / "cell_002.py").exists() and (tmp_path / "pyrua_system.md").exists()


def test_bridge_routes_pyrua_tags():
    from so101_adapter.realrun.bridge import TAG_RE

    m = TAG_RE.match("[pyrua:claude-sonnet-5-5:both:high] 123 uncap the marker")
    assert m and m.groups()[:4] == ("pyrua", "claude-sonnet-5-5", "both", "high")
    assert m.group(5) is None                        # the ASPIRE-only Mode field (12-04) is absent


def test_finish_goes_through_the_independent_check(tmp_path):
    """12-04: finish(success) is checked by the run's independent check before the episode ends; a failed check
    sends the agent back to work with the reason (the mock repeats finish, which the gate then passes)."""
    from so101_adapter.realrun.agents import MockCoder

    ex = FakeEx()
    verdicts = iter([(False, "independent check fail: model_judge: only the sleeves are folded"),
                     (True, "independent check pass: model_judge: folded")])
    asked = []
    ex.done_gate = lambda: (asked.append(1), next(verdicts))[1]
    res = pyrua.pyrua_agent(ex, "fold the shirt", MockCoder(), tmp_path, max_cells=5)
    assert len(asked) == 2 and res["success"] and res["verified"]["ok"] is True
    turns = [json.loads(l) for l in (tmp_path / "pyrua_turns.jsonl").read_text().splitlines()]
    assert [t.get("rejected", "")[:30] for t in turns if t["tool"] == "finish"][0].startswith("independent check fail")
    assert any("finish NOT accepted" in l for l in ex.lines)
