"""Graph-as-Policy (GAP) agent for the real SO-101 bridge (``RealExecutor``).

Tag format on the station page: ``[gap:<model>:<arm>:<effort>] <id> <task>``.
Uses the bridge's ``ClaudeCoder`` (or ``MockCoder``) to compile and iteratively repair a ``workflow.json``
flowchart, then executes it deterministically through ``RealExecutor``'s safety-checked motion primitives.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ..integrations.gap import GAP_SRC, SO101_NOTES, _ensure_gap


def _make_real_tools(ex, *, locate_fn=None) -> list:
    """Wrap ``RealExecutor`` primitives as typed ``gap_policy.ToolSpec`` boxes."""
    gap_policy = _ensure_gap()
    ToolSpec = gap_policy.ToolSpec
    default_arm = ex.enabled[0] if getattr(ex, "enabled", None) else "right"

    def _arm(arm: str | None) -> str:
        return arm or default_arm

    def _check_reply(reply: Any, label: str) -> dict[str, Any]:
        text = str(reply)
        low = text.lower()
        if low.startswith("refused") or "unreachable" in low or "failed" in low:
            raise ValueError(f"{label}: {text}")
        return {"reply": text}

    def state() -> dict[str, Any]:
        return ex.state()

    def move_tool(
        x: float,
        y: float,
        z: float,
        pitch_deg: float = 90.0,
        yaw_deg: float | None = None,
        arm: str | None = None,
    ) -> dict[str, Any]:
        return _check_reply(ex.move_tool(_arm(arm), float(x), float(y), float(z), pitch=float(pitch_deg), yaw=yaw_deg), "move_tool")

    def open_gripper(arm: str | None = None) -> dict[str, Any]:
        return _check_reply(ex.gripper(_arm(arm), 1.0), "open_gripper")

    def close_gripper(arm: str | None = None, opening: float = 0.0) -> dict[str, Any]:
        return _check_reply(ex.gripper(_arm(arm), float(opening)), "close_gripper")

    def home(arm: str | None = None) -> dict[str, Any]:
        return _check_reply(ex.home(_arm(arm)), "home")

    def locate(query: str, height_m: float = 0.0, camera: str = "overhead") -> dict[str, Any]:
        if locate_fn is None:
            raise ValueError(f"cannot locate {query!r}: no locate_fn configured")
        res = locate_fn(query, height_m, camera)
        if not isinstance(res, dict) or "position" not in res:
            raise ValueError(f"cannot locate {query!r}: {res}")
        return res

    num = {"type": "number"}
    opt_num = {"type": ["number", "null"]}
    opt_arm = {"type": ["string", "null"], "enum": ["left", "right", None]}
    return [
        ToolSpec(
            name="state",
            fn=state,
            description="Read current commanded/measured positions and gripper openings of enabled arms.",
            parameters={"type": "object", "properties": {}},
            exits=("ok", "error"),
        ),
        ToolSpec(
            name="locate",
            fn=locate,
            description="Locate a described object on the table -> {position: [x, y, z], ...}.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "height_m": num,
                    "camera": {"type": "string"},
                },
                "required": ["query"],
            },
            exits=("ok", "not_found", "error"),
        ),
        ToolSpec(
            name="move_tool",
            fn=move_tool,
            description="Move arm tool point to (x, y, z) m with pitch_deg (90=down, 75/60=tilted) and optional yaw_deg.",
            parameters={
                "type": "object",
                "properties": {"x": num, "y": num, "z": num, "pitch_deg": num, "yaw_deg": opt_num, "arm": opt_arm},
                "required": ["x", "y", "z"],
            },
            exits=("ok", "unreachable", "refused", "error"),
        ),
        ToolSpec(
            name="open_gripper",
            fn=open_gripper,
            description="Open the gripper fully.",
            parameters={"type": "object", "properties": {"arm": opt_arm}},
            exits=("ok", "error"),
        ),
        ToolSpec(
            name="close_gripper",
            fn=close_gripper,
            description="Close the gripper (default opening=0.0).",
            parameters={"type": "object", "properties": {"arm": opt_arm, "opening": num}},
            exits=("ok", "error"),
        ),
        ToolSpec(
            name="home",
            fn=home,
            description="Return arm to its home posture.",
            parameters={"type": "object", "properties": {"arm": opt_arm}},
            exits=("ok", "error"),
        ),
    ]


def _mock_real_workflow(default_arm: str = "right") -> dict[str, Any]:
    return {
        "name": "mock_real_gap",
        "entry": "open_g",
        "max_steps": 10,
        "inputs": {"arm": default_arm},
        "nodes": {
            "open_g": {
                "kind": "tool",
                "tool": "open_gripper",
                "args": {"arm": {"$ref": "inputs.arm"}},
                "next": {"ok": "close_partial", "error": "FAIL"},
            },
            "close_partial": {
                "kind": "tool",
                "tool": "close_gripper",
                "args": {"arm": {"$ref": "inputs.arm"}, "opening": 0.3},
                "next": {"ok": "go_home", "error": "FAIL"},
            },
            "go_home": {
                "kind": "tool",
                "tool": "home",
                "args": {"arm": {"$ref": "inputs.arm"}},
                "next": {"ok": "DONE", "error": "FAIL"},
            },
        },
    }


def gap_agent(
    ex,
    task: str,
    coder,
    log_dir: Path,
    *,
    max_rounds: int = 3,
    status=None,
    locate_fn=None,
) -> dict[str, Any]:
    """Run the Graph-as-Policy compile-and-execute loop on ``RealExecutor``."""
    gap_policy = _ensure_gap()
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tools = _make_real_tools(ex, locate_fn=locate_fn)
    default_arm = ex.enabled[0] if getattr(ex, "enabled", None) else "right"

    is_mock = type(coder).__name__ == "MockCoder"

    def _complete(system_prompt: str, messages: list[dict[str, Any]], label: str) -> str:
        if status:
            status(f"gap: compiling flowchart ({label})")
        if is_mock:
            return f"```json\n{json.dumps(_mock_real_workflow(default_arm), indent=2)}\n```"
        _, text = coder.complete(system_prompt, messages, label=label)
        return text

    round_num = {"i": 0}
    verified_info: dict[str, Any] = {}

    def _evaluate(wf: dict[str, Any]):
        round_num["i"] += 1
        rnd = round_num["i"]
        (log_dir / f"workflow_round_{rnd}.json").write_text(json.dumps(wf, indent=2))
        if status:
            status(f"gap: running flowchart round {rnd}")
        ex.console(f"--- gap round {rnd}: running {wf.get('name', 'workflow')}")
        executor = gap_policy.GraphExecutor(
            tools,
            on_step=lambda s: ex.console(f"  gap[{s.step}] {s.node} ({s.tool or s.kind}) --[{s.exit_status}]--> {s.next_node}"),
        )
        exec_res = executor.run(wf, inputs={"arm": default_arm})
        (log_dir / f"trace_round_{rnd}.json").write_text(json.dumps(exec_res.as_dict(), indent=2))
        if not exec_res.ok:
            return exec_res, False, f"Graph ended with {exec_res.terminal}: {exec_res.reason}"

        done_gate = getattr(ex, "done_gate", None)
        if callable(done_gate):
            ok, evidence = done_gate()
            verified_info.clear()
            verified_info.update({"ok": bool(ok), "evidence": evidence})
            if not ok:
                ex.console(f"gap: finish NOT accepted ({evidence})")
                return exec_res, False, f"Independent check failed: {evidence}"
        return exec_res, True, "completed"

    compiled = gap_policy.compile_and_improve(
        task,
        tools,
        complete_fn=_complete,
        evaluate_fn=_evaluate,
        max_rounds=max_rounds,
        extra_notes=SO101_NOTES + f"\nEnabled arms: {list(getattr(ex, 'enabled', (default_arm,)))}.",
    )
    if compiled.workflow is not None:
        (log_dir / "workflow_final.json").write_text(json.dumps(compiled.workflow, indent=2))

    return {
        "success": compiled.success,
        "rounds": len(compiled.rounds),
        "summary": (
            f"gap succeeded in {len(compiled.rounds)} round(s)"
            if compiled.success
            else f"gap did not finish after {len(compiled.rounds)} round(s)"
        ),
        "workflow": compiled.workflow,
        "trace": compiled.final_execution.as_dict() if compiled.final_execution else None,
        **({"verified": verified_info} if verified_info else {}),
    }
