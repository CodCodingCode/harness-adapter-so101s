"""A scripted stand-in for the model (no API call): fixed tool calls that exercise the whole AMP1 path.

It reads the robot, looks through a camera, lifts the left gripper 3 cm through preview + execute, closes the
right gripper, finishes the episode and submits a report: every process, the link, the executor and both arms.
"""

from __future__ import annotations

import time

from . import ensure_amp

ensure_amp()

from amp.agents.llm.base import Turn  # noqa: E402

CELLS = [
    """emb = ep.observe()["embodiment"]
print([a["name"] for a in emb["arms"]], [e["name"] for e in emb["end_effectors"]],
      [(c["name"], c["role"]) for c in emb["cameras"]])
r = ep.observe()["robot"]
print("q", np.round(r["q"], 3).tolist())
show(ep.rgb("overhead"), "overhead")""",
    """h = ep.ee("left_hand")
tcp = ep.observe()["robot"]["end_effectors"]["left_hand"]["tcp_pose"]
up = rh.offset_pose(tcp, dz=0.03)
ik = h.ik(up)
print("ik reachable", ik["reachable"], [(s["pos_err_mm"], s["rot_err_deg"]) for s in ik["solutions"][:2]])
pv = h.preview([rh.waypoint(2.0, up)])
print("preview ok", pv["ok"], rh.explain(pv))
res = h.execute([rh.waypoint(2.0, up)])
print("executed", res if not isinstance(res, dict) else {k: res[k] for k in list(res)[:6]})
after = ep.observe()["robot"]["end_effectors"]["left_hand"]["tcp_pose"]
print("dz mm", round((after[2] - tcp[2]) * 1000, 1))""",
    """g = ep.ee("right_hand").gripper(True, duration=1.5)
o = ep.observe()["robot"]["end_effectors"]["right_hand"]
print("right gripper measured", round(o["gripper_measured"], 3))""",
]


class MockLLM:
    """AMP LLMClient look-alike: create(system, messages, tools) -> Turn."""

    provider = "mock"
    deadline = None
    should_abort = None

    def __init__(self):
        self.calls = 0
        self.finished = False

    def _turn(self, name: str, inp: dict) -> Turn:
        self.calls += 1
        return Turn(content=[{"type": "text", "text": f"(mock step {self.calls})"},
                             {"type": "tool_use", "id": f"toolu_mock{self.calls:03d}", "name": name, "input": inp}],
                    stop_reason="tool_use", usage={"input_tokens": 0, "output_tokens": 0}, cost_usd=0.0,
                    request_id=f"mock-{self.calls}", latency_s=0.0, attempts=1, ratelimit={}, cost_source="mock")

    def create(self, *, system, messages, tools, **_) -> Turn:
        last = messages[-1] if messages else {}
        text = str(last.get("content"))
        over = "episode is over" in text.lower() or "EpisodeOver" in text
        if over or self.finished and self.calls > len(CELLS):
            return self._turn("submit_report", {
                "outcome_belief": "unsure", "interpretation": "mock agent: a scripted path test, no task",
                "plan": "read the robot, lift the left gripper 3 cm, close the right gripper, finish",
                "steps": [{"what": c.splitlines()[0][:80], "why": "path test", "result": "see the transcript"}
                          for c in CELLS],
                "key_images": [], "diagnosis": "mock run: no task attempted", "lessons": ""})
        if self.calls < len(CELLS):
            return self._turn("python", {"code": CELLS[self.calls], "timeout_s": 300})
        self.finished = True
        time.sleep(0.1)
        return self._turn("finish_episode", {"reason": "mock agent: scripted path test done"})
