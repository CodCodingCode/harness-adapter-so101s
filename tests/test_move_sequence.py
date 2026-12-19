"""move_sequence (RealExecutor.run_sequence): every step checked before any moves; all-or-nothing; then back to back."""

import importlib.util
import io
import json
import threading
import time

import numpy as np
import pytest


def _have(*m):
    try:
        return all(importlib.util.find_spec(x) is not None for x in m)
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have("harness.real.rigmodel", "mujoco"), reason="needs the station model")


@pytest.fixture
def ex():
    from PIL import Image

    from so101_adapter import grippers
    from so101_adapter.realrun.live_agent import CAMS, RealExecutor

    class G:
        latest = {}

    buf = io.BytesIO()
    Image.fromarray(np.full((480, 640, 3), 120, np.uint8)).save(buf, format="JPEG")
    for c in CAMS:
        G.latest[c] = (time.time(), buf.getvalue())
    e = RealExecutor(grippers.rig_model(), G())
    stop = threading.Event()

    def station():                         # a fake station: takes every answer, reports a (blank) reading
        while not stop.is_set():
            e.on_request({"tick": 1})
            e.accepted()
            time.sleep(0.002)

    t = threading.Thread(target=station, daemon=True)
    t.start()
    yield e
    stop.set()
    t.join(1)


PICK = [{"action": "gripper", "arm": "left", "opening": 0.5},
        {"action": "move_tool", "arm": "left", "x": -0.05, "y": 0.0, "z": 0.08, "pitch_deg": 90, "yaw_deg": None},
        {"action": "move_tool", "arm": "left", "x": -0.05, "y": 0.0, "z": 0.04, "pitch_deg": 90, "yaw_deg": None},
        {"action": "gripper", "arm": "left", "opening": 0.0},
        {"action": "move_tool", "arm": "left", "x": -0.05, "y": 0.0, "z": 0.08, "pitch_deg": 90, "yaw_deg": None}]


def test_refused_step_moves_nothing(ex):
    q0, g0 = {s: ex.q[s].copy() for s in ex.q}, dict(ex.g)
    bad = PICK[:3] + [{"action": "move_tool", "arm": "left", "x": 0.6, "y": 0.6, "z": 0.03, "pitch_deg": 90,
                       "yaw_deg": None}]
    res = ex.run_sequence(bad)
    assert res["ran"] is False and res["refused"].startswith("step 4") and len(res["steps"]) == 3
    assert ex.enqueued == 0 and ex.g == g0 and all(np.allclose(ex.q[s], q0[s]) for s in q0)


def test_runs_all_steps_back_to_back(ex):
    from so101_adapter.realrun.live_agent import run_tool

    out = run_tool(ex, "move_sequence", {"steps": PICK})
    res = json.loads(out[0]["text"])
    assert res["ran"] is True and res["refused"] is None and len(res["steps"]) == len(PICK)
    assert all(s.startswith("done: ") for s in res["steps"])
    assert any(b["type"] == "image" for b in out)              # the left wrist after the close
    assert ex.consumed >= ex.enqueued > 0 and ex.g["left"] == 0.0
    tool = ex.twin.kinematics["left"].fk(ex.q["left"])[0]
    assert np.allclose(tool, [-0.05, 0.0, 0.08], atol=0.01), tool


def test_move_arms_inside_planning_does_not_move(ex):
    q0 = {s: ex.q[s].copy() for s in ex.q}
    seq = [{"action": "move_arms", "left": {"x": -0.05, "y": 0.0, "z": 0.08}, "right": {"x": 0.05, "y": 0.0, "z": 0.08}},
           {"action": "move_tool", "arm": "left", "x": 0.6, "y": 0.6, "z": 0.03}]
    res = ex.run_sequence(seq)
    assert res["ran"] is False and res["refused"].startswith("step 2"), res["refused"]
    assert ex.enqueued == 0
    assert all(np.allclose(ex.q[s], q0[s]) for s in q0)


def test_tool_schemas_are_strict_mode_valid():
    """The bridge sends every tool with strict: true. The API refused 'maxItems' (live run 2026-12-04 15:51) and an
    object without additionalProperties: false (15:57): every run failed at its first request."""
    from so101_adapter.realrun.live_agent import TOOLS

    banned = {"maxItems", "minItems", "minimum", "maximum", "multipleOf", "minLength", "maxLength"}

    def walk(node, path, in_props=False):
        if isinstance(node, dict):
            if not in_props:
                assert not banned & set(node), f"{path}: {banned & set(node)}"
                if node.get("type") == "object":
                    assert node.get("additionalProperties") is False, f"{path}: additionalProperties must be false"
                    assert set(node.get("required", [])) == set(node.get("properties", {})), \
                        f"{path}: every property must be required"
            for k, v in node.items():
                walk(v, f"{path}.{k}", in_props=(k == "properties" and not in_props))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    for t in TOOLS:
        if t.get("strict", True):                      # tools sent with strict: true (agents.py default)
            walk(t["input_schema"], t["name"])
    # Opt-outs: with all 15 tools strict the API refused the compiled grammar as too large (12-04 15:59, 16:01).
    # Only tools that move nothing, or validate every step before anything moves, may opt out.
    assert sorted(t["name"] for t in TOOLS if t.get("strict", True) is False) == ["move_sequence", "preview_move"]


def test_strict_shaped_steps_run(ex):
    """Steps exactly as strict mode makes Claude send them (every field present, yaw null) plan and run."""
    steps = [{"action": "gripper", "arm": "left", "opening": 0.5},
             {"action": "move_tool", "arm": "left", "x": -0.05, "y": 0.0, "z": 0.08, "pitch_deg": 90,
              "yaw_deg": None, "tip": "center"},
             {"action": "home", "arm": "left"}]
    res = ex.run_sequence(steps)
    assert res["ran"] is True and res["refused"] is None and len(res["steps"]) == 3


def test_bridge_reads_aspire_mode_from_the_tag():
    """The station page's Mode menu (12-04) appends :steps / :program to ASPIRE tags; older tags carry none."""
    from so101_adapter.realrun.bridge import TAG_RE

    assert TAG_RE.match("[aspire:claude-sonnet-5-5:both:high:program] 1 fold").group(5) == "program"
    assert TAG_RE.match("[aspire:claude-sonnet-5-5:both:high:steps] 1 fold").group(5) == "steps"
    assert TAG_RE.match("[aspire:claude-sonnet-5-5:both:high] 1 fold").group(5) is None


def test_a_held_arm_is_reported_not_done():
    """12-04 16:20: the station's IK held the left arm still while every reply said "done". The bridge now compares
    the measured tool point with the commanded one and tells the model when the arm did not get there."""
    from PIL import Image

    from so101_adapter import grippers
    from so101_adapter.realrun.live_agent import CAMS, RealExecutor

    class G:
        latest = {}

    buf = io.BytesIO()
    Image.fromarray(np.full((480, 640, 3), 120, np.uint8)).save(buf, format="JPEG")
    for c in CAMS:
        G.latest[c] = (time.time(), buf.getvalue())
    e = RealExecutor(grippers.rig_model(), G())
    frozen = {s: list(map(float, e.rig.fk(s, e.q[s])[0])) for s in ("left", "right")}   # where the arms start
    stop = threading.Event()

    def station():                         # takes every row, but reports the arms never moving
        while not stop.is_set():
            e.on_request({f"state.{s}_eef_xyz": frozen[s] for s in frozen} |
                         {f"state.{s}_grip": [e.g[s] * 100] for s in frozen})
            e.accepted()
            time.sleep(0.002)

    t = threading.Thread(target=station, daemon=True)
    t.start()
    try:
        out = e.move_tool("left", -0.05, 0.0, 0.08, 90, None)
        assert out.startswith("done: ") and "did NOT get there" in out, out
        res = e.run_sequence([{"action": "move_tool", "arm": "left", "x": -0.05, "y": 0.0, "z": 0.12,
                               "pitch_deg": 90, "yaw_deg": None, "tip": "center"}])
        assert res["ran"] and "did NOT get there" in res.get("reach", ""), res
        assert "did NOT get there" not in e.gripper("left", 0.5)      # a gripper change moves no arm: no check
    finally:
        stop.set()
        t.join(1)


def test_a_reached_move_has_no_note(ex):
    """With a station that reports the arm where it was sent, nothing is added (the fixture reports no readings, so
    this checks the no-reading path stays silent too)."""
    out = ex.move_tool("left", -0.05, 0.0, 0.08, 90, None)
    assert "did NOT" not in out and "stopped" not in out, out


def test_an_arm_that_arrives_gets_no_warning():
    from PIL import Image

    from so101_adapter import grippers
    from so101_adapter.realrun.live_agent import CAMS, RealExecutor

    class G:
        latest = {}

    buf = io.BytesIO()
    Image.fromarray(np.full((480, 640, 3), 120, np.uint8)).save(buf, format="JPEG")
    for c in CAMS:
        G.latest[c] = (time.time(), buf.getvalue())
    e = RealExecutor(grippers.rig_model(), G())
    stop = threading.Event()

    def station():                         # reports each arm exactly where it was commanded
        while not stop.is_set():
            e.on_request({f"state.{s}_eef_xyz": list(map(float, e.rig.fk(s, e.q[s])[0])) for s in ("left", "right")} |
                         {f"state.{s}_grip": [e.g[s] * 100] for s in ("left", "right")})
            e.accepted()
            time.sleep(0.002)

    t = threading.Thread(target=station, daemon=True)
    t.start()
    try:
        out = e.move_tool("left", -0.05, 0.0, 0.08, 90, None)
        assert out.startswith("done: ") and "did NOT" not in out and "stopped" not in out, out
    finally:
        stop.set()
        t.join(1)


def test_look_can_pick_cameras(ex):
    """look(cameras=[...]): only those cameras; one camera alone at full size; [] = all three."""
    from so101_adapter.realrun.live_agent import run_tool

    def cams(out):
        return [b["text"] for b in out if b["type"] == "text" and "camera" in b["text"] and not
                b["text"].startswith("commanded")]

    assert cams(run_tool(ex, "look", {"cameras": ["left_wrist"]})) == ["left_wrist camera:"]
    two = cams(run_tool(ex, "look", {"cameras": ["overhead", "right_wrist"]}))
    assert two == ["overhead camera:", "right_wrist camera (half size):"]
    assert len(cams(run_tool(ex, "look", {"cameras": []}))) == 3
    with pytest.raises(ValueError):
        run_tool(ex, "look", {"cameras": ["front"]})


def test_look_find_one_call(ex, monkeypatch):
    """look(find=...): the look's images plus localize_object on the SAME frame, in one tool result; a failed find
    keeps the look."""
    from types import SimpleNamespace

    from so101_adapter.realrun import live_agent as la

    seen = []

    class FakeSam3:
        def segment(self, rgb, description):
            seen.append(rgb)
            m = np.zeros(rgb.shape[:2], bool)
            m[200:240, 300:340] = True
            return [SimpleNamespace(mask=m, score=0.9)]

    monkeypatch.setattr(la, "_sam3", lambda: FakeSam3())
    out = la.run_tool(ex, "look", {"cameras": ["overhead"], "find": "red cube", "find_camera": None,
                                   "find_height_m": None})
    texts = [b["text"] for b in out if b["type"] == "text"]
    assert texts[0] == "overhead camera:"
    assert any(t.startswith("commanded state") for t in texts)
    res = json.loads(next(t for t in texts if t.startswith('{"camera"')).split("\n")[0])
    assert res["camera"] == "overhead" and res["plane_z_m"] == 0.01 and len(res["candidates"]) == 1
    assert sum(b["type"] == "image" for b in out) == 2          # the look image + the mask overlay
    assert len(seen) == 1 and seen[0].shape == (480, 640, 3)

    class NoSam3:
        def segment(self, rgb, description):
            raise ConnectionError("SAM3 down")

    monkeypatch.setattr(la, "_sam3", lambda: NoSam3())
    out = la.run_tool(ex, "look", {"cameras": [], "find": "red cube", "find_camera": "left_wrist", "find_height_m": 0.02})
    assert sum(b["type"] == "image" for b in out) == 3          # the look survives
    assert "failed: ConnectionError: SAM3 down" in out[-1]["text"]
    out = la.run_tool(ex, "look", {"cameras": ["overhead"], "find": None, "find_camera": None, "find_height_m": None})
    assert sum(b["type"] == "image" for b in out) == 1          # no find: a plain look


def test_wait_fresh_frames():
    """Returns once each camera has delivered new frames (not after the fixed cap); a stalled camera hits the cap."""
    from so101_adapter.realrun.live_agent import wait_fresh_frames

    class G:
        latest = {"overhead": (0.0, b"a"), "left_wrist": (0.0, b"b")}

    g, stop = G(), threading.Event()

    def stream():                                  # ~33 fps on both cameras
        while not stop.is_set():
            for c in g.latest:
                g.latest[c] = (time.time(), b"x")
            time.sleep(0.03)

    t = threading.Thread(target=stream, daemon=True)
    t.start()
    try:
        waited = wait_fresh_frames(g, cap_s=1.0, floor_s=0.05)
        assert 0.05 <= waited < 0.5
    finally:
        stop.set()
        t.join(1)
    waited = wait_fresh_frames(g, ("overhead",), cap_s=0.15, floor_s=0.05)   # nothing new arrives
    assert 0.15 <= waited < 0.3


def test_program_sandbox_selection(monkeypatch):
    """Model-written programs (CaP-X / ASPIRE program mode) run only in a sandbox: macOS sandbox-exec, bubblewrap in
    WSL on the Windows laptop (12-04), bubblewrap on Linux; never unsandboxed unless explicitly allowed."""
    from so101_adapter.realrun import live_agent, pyrua_agent

    monkeypatch.setattr(live_agent, "program_sandbox_mode", lambda: "refuse")
    with pytest.raises(RuntimeError, match="needs a sandbox"):
        live_agent._program_sandbox("print(1)")
    monkeypatch.setattr(live_agent, "program_sandbox_mode", lambda: "macos")
    cmd, workdir, _ = live_agent._program_sandbox("print(1)")
    assert cmd[0] == "/usr/bin/sandbox-exec" and (workdir / "program.py").exists()
    monkeypatch.setattr(live_agent, "program_sandbox_mode", lambda: "bwrap")
    cmd, workdir, kw = live_agent._program_sandbox("print(1)")
    assert cmd[1].endswith("bwrap_program.sh") and cmd[-1] == str(workdir) and kw["env"] == {"PATH": "/usr/bin:/bin"}
    monkeypatch.setenv("SO101_PYRUA_SANDBOX", "none")
    monkeypatch.delenv("SO101_ALLOW_UNSANDBOXED", raising=False)
    assert pyrua_agent.sandbox_mode() == "refuse"          # "none" needs the explicit opt-in
