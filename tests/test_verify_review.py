"""Independent run verdict (tools/verify.py), move preview (RealExecutor.preview_move) and failure review
(realrun/review.py). No station and no Claude call: synthetic images, a fake camera, a fake coder."""

import importlib.util
import io
import json
import time

import numpy as np
import pytest

from so101_adapter.tools.verify import Verifier, colors_in, combine, image_change

RED, BLUE = (220, 20, 30), (20, 40, 220)


class PlaneCam:
    """1 px = 1 mm on the table, origin at pixel (320, 240)."""

    def pixels_to_plane(self, px, z):
        px = np.asarray(px, float).reshape(-1, 2)
        return np.column_stack([(px[:, 0] - 320) / 1000, (240 - px[:, 1]) / 1000, np.full(len(px), z)])


def scene(red_at=None, blue_at=(450, 240), red_size=20):
    img = np.full((480, 640, 3), 200, np.uint8)
    if blue_at:
        u, v = blue_at
        img[v - 50:v + 50, u - 50:u + 50] = BLUE
    if red_at:
        u, v = red_at
        h = red_size // 2
        img[v - h:v + h, u - h:u + h] = RED
    return img


def run(before, after, task, gaps=None, extra=None):
    frames = {"overhead": before}
    v = Verifier(frames=lambda: dict(frames), camera=lambda _: PlaneCam(), gaps=gaps)
    v.snapshot()
    frames["overhead"] = after
    return v.verify(task, {"success": True, "summary": "claimed"}, extra)


def test_colors_and_change():
    assert colors_in("Put the red cube in the grey box") == ["red", "grey"]
    a = scene(red_at=(200, 240))
    assert image_change(a, a)["changed_frac"] == 0
    assert image_change(a, scene(red_at=(450, 240)))["changed_frac"] > 0


def test_place_pass_fail_unknown():
    task = "put the red cube in the blue box"
    ok = run(scene(red_at=(200, 240)), scene(red_at=(455, 245)), task)
    assert ok["verdict"] == "pass", ok
    assert ok["claim"]["success"] is True                    # the claim is kept, not used
    miss = run(scene(red_at=(200, 240)), scene(red_at=(300, 300)), task)
    assert miss["verdict"] == "fail"
    still = run(scene(red_at=(200, 240)), scene(red_at=(200, 240)), task)
    assert still["verdict"] == "fail"
    assert any(c["name"] == "scene_changed" and c["ok"] is False for c in still["checks"])
    hidden = run(scene(red_at=(200, 240)), scene(red_at=None), task)
    assert hidden["verdict"] in ("fail", "unknown")         # moved but not seen: never a pass
    assert hidden["verdict"] != "pass"


def test_holding_closed_on_nothing():
    rep = run(scene(red_at=(200, 240)), scene(red_at=None), "pick up the red cube", gaps=lambda: {"right": 0.001})
    assert rep["verdict"] == "fail"
    held = run(scene(red_at=(200, 240)), scene(red_at=None), "pick up the red cube", gaps=lambda: {"right": 0.017})
    assert held["verdict"] == "pass", held


def test_gate_only_when_nothing_measured():
    rep = run(scene(), scene(), "wave hello", extra=[{"name": "done_gate", "kind": "model", "ok": True,
                                                         "evidence": "judge"}])
    assert rep["verdict"] == "pass"
    assert combine([{"kind": "measured", "ok": False}, {"kind": "model", "ok": True}]) == "fail"
    assert combine([{"kind": "measured", "ok": None}]) == "unknown"


# ----------------------------------------------------------------------------------------------- review
def fake_run(tmp_path, verdict="fail"):
    d = tmp_path / "20261204-150000_aspire_live"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"task": "put the red cube in the blue box"}))
    (d / "result.json").write_text(json.dumps({"status": "aspire: finished", "result": {"success": True},
                                               "motions": [{"what": "move_tool right", "rows": 10}]}))
    (d / "verify.json").write_text(json.dumps({"verdict": verdict, "checks": []}))
    with open(d / "aspire_steps.jsonl", "w") as f:
        for i in range(400):
            f.write(json.dumps({"step": i, "tool": "move_tool", "input": {"x": i}, "result": "done " + "x" * 600}) + "\n")
    return d


class FakeCoder:
    model, cost = "claude-sonnet-5-5", 0.0

    def __init__(self):
        self.calls = []

    def complete(self, system, messages, label):
        self.calls.append((system, messages, label))
        return [], "## What happened\nmissed\n## Root cause\nx\n## Proposed skill changes\n- grasp.md\n## Harness or tool issues\nnone"


def test_review_digest_and_write(tmp_path):
    from so101_adapter.realrun import review

    d = fake_run(tmp_path)
    text = review.digest(d)
    assert len(text) < review.DIGEST_MAX_CHARS + 20000
    assert "[399] move_tool" in text and "first" in text      # newest steps kept, the cut is said
    assert review.should_review(d)[0] and not review.should_review(d, "0")[0]
    c = FakeCoder()
    out = review.review_run(d, c, write_proposed=False)
    assert out.exists() and "did not run it" in out.read_text()
    assert c.calls[0][2] == "review"
    assert review.review_run(d, FakeCoder(), max_usd=0.0001, write_proposed=False) is None
    (d / "verify.json").write_text(json.dumps({"verdict": "pass"}))
    assert not review.should_review(d)[0] and review.should_review(d, "all")[0]


# ----------------------------------------------------------------------------------------------- preview
def _have(*m):
    try:
        return all(importlib.util.find_spec(x) is not None for x in m)
    except (ImportError, ValueError):
        return False


@pytest.mark.skipif(not _have("harness.real.rigmodel", "mujoco"), reason="needs the station model")
def test_preview_moves_nothing():
    from PIL import Image

    from so101_adapter import grippers
    from so101_adapter.realrun.live_agent import CAMS, RealExecutor, run_tool

    class G:
        latest = {}

    buf = io.BytesIO()
    Image.fromarray(np.full((480, 640, 3), 120, np.uint8)).save(buf, format="JPEG")
    for c in CAMS:
        G.latest[c] = (time.time(), buf.getvalue())
    ex = RealExecutor(grippers.rig_model(), G())
    q0 = {s: ex.q[s].copy() for s in ex.q}
    out = run_tool(ex, "preview_move", {"arm": "left", "x": -0.05, "y": 0.0, "z": 0.04, "pitch_deg": 90,
                                        "yaw_deg": None, "tip": "center", "opening": 0.4})
    res = json.loads(out[0]["text"].split(": ", 1)[1])
    assert res["ok"] and res["moved"] is False and res["clearance_mm"]["fingertips_to_table"] > 0
    assert sum(b["type"] == "image" for b in out) >= 1
    far = json.loads(run_tool(ex, "preview_move", {"arm": "left", "x": 0.6, "y": 0.6, "z": 0.03, "pitch_deg": 90,
                                                   "yaw_deg": None, "tip": "center", "opening": None})[0]["text"]
                     .split(": ", 1)[1])
    assert not far["ok"] and "REFUSED" in far["would"]
    assert ex.enqueued == 0 and all(np.allclose(ex.q[s], q0[s]) for s in q0)


def test_model_judge_decides_only_unmeasurable_runs(monkeypatch):
    """12-04: free-form tasks ("fold the shirt") always came out "unknown". The bridge now asks an independent judge
    (images only, never the agent's claim); pass / fail / unsure map to the verdict, unsure stays unknown."""
    from types import SimpleNamespace

    from so101_adapter.realrun import bridge
    from so101_adapter.tools.verify import combine

    seen = {}

    def fake_coder(reply):
        class C:
            def __init__(self, *a, **k):
                pass

            def complete(self, system, messages, label):
                seen["text"] = " ".join(b.get("text", "") for b in messages[0]["content"] if b["type"] == "text")
                seen["images"] = sum(b["type"] == "image" for b in messages[0]["content"])
                return [], reply
        return C

    img = np.full((480, 640, 3), 120, np.uint8)
    me = SimpleNamespace(llm="claude", budget=None, _frames_now=lambda: {"overhead": img, "left_wrist": img})
    run = SimpleNamespace(task="fold the shirt", result={"success": True, "summary": "I folded it perfectly"})
    ver = SimpleNamespace(view="overhead", before={"overhead": img})
    unknown = {"name": "scene_changed", "kind": "measured", "ok": None, "evidence": ""}
    for reply, verdict in (("VERDICT: pass\nfolded", "pass"), ("VERDICT: fail\nonly sleeves", "fail"),
                           ("VERDICT: unsure\narms block it", "unknown"), ("no verdict line", "unknown")):
        monkeypatch.setattr(bridge, "ClaudeCoder", fake_coder(reply))
        check = bridge.Bridge._judge(me, run, ver)
        assert check["kind"] == "model" and combine([unknown, check]) == verdict, (reply, check)
    assert "fold the shirt" in seen["text"] and "perfectly" not in seen["text"]    # the claim never reaches the judge
    assert seen["images"] == 3                                                     # before, after, one wrist
    assert bridge.Bridge._judge(SimpleNamespace(llm="mock"), run, ver)["ok"] is None


def test_done_gate_runs_the_independent_check_at_every_claim():
    """check_done (ASPIRE steps and program mode) uses the bridge's gate when set; the gate sends "cannot tell" back
    once (to clear the view), then accepts it, so a run can never loop on an undecidable check."""
    from types import SimpleNamespace

    from so101_adapter.realrun import bridge
    from so101_adapter.realrun.live_agent import check_done

    ex = SimpleNamespace(done_gate=lambda: (False, "independent check fail: x"))
    assert check_done(ex, "fold the shirt", None, None) == (False, "independent check fail: x")

    answers = iter([(None, "unknown"), (None, "unknown"), (False, "fail"), (True, "pass")])
    me = SimpleNamespace(_check_now=lambda r, v: next(answers))
    gate = bridge.Bridge._done_gate(me, None, None)
    first = gate()
    assert first[0] is False and "move the arms out of the" in first[1]   # unknown, the first time: clear the view
    assert gate() == (None, "unknown")                                     # unknown again: accepted
    assert gate() == (False, "fail") and gate() == (True, "pass")
