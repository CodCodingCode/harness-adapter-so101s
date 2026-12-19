"""Graph-as-Policy (GAP) on the SO-101 twin: thin adapter over ``so101_adapter.tools.Toolkit``.

Zero changes to ``so101_adapter/tools/``. Every flowchart tool box delegates straight to ``Toolkit``, and
``Toolkit``'s ``ValueError`` refusals become typed GaP exits (``unreachable``, ``not_found``, ``refused``,
``error``) so conditional recovery edges inside ``workflow.json`` work natively.

Run an oracle flowchart on the MuJoCo twin (zero LLM cost):
    python -m so101_adapter.integrations.gap run --workflow ../GAP/examples/so101_pick_place.json --seed 0

Run the outer compile-and-repair loop (mock or Claude):
    python -m so101_adapter.integrations.gap compile --llm mock --seed 0
    python -m so101_adapter.integrations.gap compile --llm claude --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from ..tools import Toolkit, TwinRobot
from ..twin import So101Twin

GAP_SRC = Path(os.environ.get("SO101_GAP_SRC") or Path(__file__).resolve().parents[3] / "GAP")
DEFAULT_WORKFLOW = GAP_SRC / "examples" / "so101_pick_place.json"


def _ensure_gap():
    if str(GAP_SRC) not in sys.path and (GAP_SRC / "gap_policy" / "__init__.py").is_file():
        sys.path.insert(0, str(GAP_SRC))
    import gap_policy

    return gap_policy


SO101_NOTES = (
    "Robot: two-arm 5-DoF SO-101 on a wooden table (world metres, table top z = 0, +y away from arm bases). "
    "RGB cameras only (no depth sensor). Always call `look` before `locate` or `plan_grasps` because at home "
    "the arms hide half the table. `pitch_deg` is finger angle below horizontal (90 = straight down; 75 or 60 "
    "reach further when 90 returns exit `unreachable`). For `close_gripper`, check `holding` with a router node "
    "and loop back to `look` if false (set `max_retries` so it cannot loop forever)."
)


def make_so101_tools(kit: Toolkit, *, default_arm: str = "left") -> list:
    """Wrap ``Toolkit`` capabilities as typed ``gap_policy.ToolSpec`` boxes."""
    gap_policy = _ensure_gap()
    ToolSpec = gap_policy.ToolSpec

    def _arm(arm: str | None) -> str:
        return arm or default_arm

    def look() -> dict[str, Any]:
        return kit.look()

    def get_state() -> dict[str, Any]:
        return kit.get_state()

    def locate(query: str, height_m: float | None = None) -> dict[str, Any]:
        return kit.locate(query, height_m=height_m)

    def plan_grasp(query: str, arm: str | None = None, height_m: float | None = None) -> dict[str, Any]:
        grasps = kit.plan_grasps(query, arm=_arm(arm), height_m=height_m, max_candidates=5)
        best = grasps[0]
        return {
            "position": best["position"],
            "pitch_deg": best["pitch_deg"],
            "yaw_deg": best["yaw_deg"],
            "width_m": best["width_m"],
            "score": best["score"],
            "arm": best["arm"],
            "candidates": grasps,
        }

    def solve_ik(
        x: float,
        y: float,
        z: float,
        pitch_deg: float = 90.0,
        yaw_deg: float | None = None,
        arm: str | None = None,
    ) -> dict[str, Any]:
        res = kit.solve_ik(_arm(arm), x, y, z, pitch_deg=pitch_deg, yaw_deg=yaw_deg)
        if not res["ok"]:
            res["_exit"] = "unreachable"
        return res

    def move_tool(
        x: float,
        y: float,
        z: float,
        pitch_deg: float = 90.0,
        yaw_deg: float | None = None,
        arm: str | None = None,
    ) -> dict[str, Any]:
        return kit.move_tool(_arm(arm), x, y, z, pitch_deg=pitch_deg, yaw_deg=yaw_deg)

    def open_gripper(arm: str | None = None) -> dict[str, Any]:
        return kit.gripper(_arm(arm), 1.0)

    def close_gripper(arm: str | None = None) -> dict[str, Any]:
        res = kit.gripper(_arm(arm), 0.0)
        res["holding"] = bool(res["opening"] > 0.04)
        return res

    def home(arm: str | None = None) -> dict[str, Any]:
        return kit.home(_arm(arm))

    num = {"type": "number"}
    opt_num = {"type": ["number", "null"]}
    opt_arm = {"type": ["string", "null"], "enum": ["left", "right", None]}
    return [
        ToolSpec(
            name="look",
            fn=look,
            description="Swing both arms out of the overhead camera's view. Call before locate/plan_grasp.",
            parameters={"type": "object", "properties": {}},
            exits=("ok", "error"),
        ),
        ToolSpec(
            name="get_state",
            fn=get_state,
            description="Read joints, tool_xyz_m, and gripper opening of both arms.",
            parameters={"type": "object", "properties": {}},
            exits=("ok", "error"),
        ),
        ToolSpec(
            name="locate",
            fn=locate,
            description="Locate an object in 3D via RGB cameras -> {position: [x,y,z], yaw_deg, size_m}.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}, "height_m": opt_num},
                "required": ["query"],
            },
            exits=("ok", "not_found", "error"),
        ),
        ToolSpec(
            name="plan_grasp",
            fn=plan_grasp,
            description="Best reachable grasp for an object -> {position: [x,y,z], pitch_deg, yaw_deg, arm}.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}, "arm": opt_arm, "height_m": opt_num},
                "required": ["query"],
            },
            exits=("ok", "not_found", "unreachable", "error"),
        ),
        ToolSpec(
            name="solve_ik",
            fn=solve_ik,
            description="Check 5-DoF IK without moving -> {ok, joints_rad, position_error_m}. Exits `unreachable` if not ok.",
            parameters={
                "type": "object",
                "properties": {"x": num, "y": num, "z": num, "pitch_deg": num, "yaw_deg": opt_num, "arm": opt_arm},
                "required": ["x", "y", "z"],
            },
            exits=("ok", "unreachable", "error"),
        ),
        ToolSpec(
            name="move_tool",
            fn=move_tool,
            description="Move tool point to (x, y, z) m with pitch_deg (90=down, 75/60=tilted) and optional yaw_deg.",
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
            description="Open the gripper fully -> {ok, opening}.",
            parameters={"type": "object", "properties": {"arm": opt_arm}},
            exits=("ok", "error"),
        ),
        ToolSpec(
            name="close_gripper",
            fn=close_gripper,
            description="Close the gripper -> {ok, opening, holding (bool: True if something is between jaws)}.",
            parameters={"type": "object", "properties": {"arm": opt_arm}},
            exits=("ok", "error"),
        ),
        ToolSpec(
            name="home",
            fn=home,
            description="Return arm to its rest posture.",
            parameters={"type": "object", "properties": {"arm": opt_arm}},
            exits=("ok", "error"),
        ),
    ]


def run_workflow_on_twin(
    workflow: dict[str, Any],
    *,
    task: str = "pick_place",
    seed: int = 0,
    placement: str = "wide",
    arm: str = "left",
    settle_steps: int = 25,
    on_step=None,
) -> dict[str, Any]:
    """Run one ``workflow.json`` deterministically on a fresh ``So101Twin`` (zero LLM calls)."""
    gap_policy = _ensure_gap()
    twin = So101Twin(task)
    try:
        twin.reset(seed=seed, placement=placement)
        kit = Toolkit.from_env(TwinRobot(twin), objects=Toolkit.objects_from_task(twin.task))
        tools = make_so101_tools(kit, default_arm=arm)
        executor = gap_policy.GraphExecutor(tools, on_step=on_step)
        exec_res = executor.run(workflow, inputs={"arm": arm})
        if settle_steps > 0:
            twin.step(settle_steps)
        task_ok = bool(twin.task_success())
        return {
            "execution": exec_res,
            "task_success": task_ok,
            "task": twin.task.language,
            "seed": seed,
            "arm": arm,
        }
    finally:
        twin.close()


def compile_on_twin(
    *,
    task: str = "pick_place",
    seed: int = 0,
    placement: str = "wide",
    arm: str = "left",
    max_rounds: int = 3,
    complete_fn,
) -> dict[str, Any]:
    """Run the outer GaP compile-and-repair loop against the SO-101 twin."""
    gap_policy = _ensure_gap()
    probe = So101Twin(task)
    try:
        probe.reset(seed=seed, placement=placement)
        instruction = probe.task.language
        kit = Toolkit.from_env(TwinRobot(probe), objects=Toolkit.objects_from_task(probe.task))
        tools = make_so101_tools(kit, default_arm=arm)
    finally:
        probe.close()

    def _eval(wf: dict[str, Any]):
        out = run_workflow_on_twin(wf, task=task, seed=seed, placement=placement, arm=arm)
        note = "twin.task_success() == True" if out["task_success"] else "twin.task_success() == False (cube not on target)"
        return out["execution"], out["task_success"], note

    compiled = gap_policy.compile_and_improve(
        instruction,
        tools,
        complete_fn=complete_fn,
        evaluate_fn=_eval,
        max_rounds=max_rounds,
        extra_notes=SO101_NOTES,
    )
    return {"compiled": compiled, "instruction": instruction, "seed": seed, "arm": arm}


def _mock_complete_fn(oracle_path: Path = DEFAULT_WORKFLOW):
    """A zero-cost mock coder that emits a broken workflow on round 1 and the oracle on round 2."""
    oracle = json.loads(oracle_path.read_text())
    calls = {"n": 0}

    def _complete(system: str, messages: list[dict[str, Any]], label: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            # Deliberately omit `look` or point to an unreachable spot so round 2 exercises the repair loop
            broken = {
                "name": "broken_first_try",
                "entry": "bad_move",
                "max_steps": 10,
                "nodes": {
                    "bad_move": {
                        "kind": "tool",
                        "tool": "move_tool",
                        "args": {"x": 0.9, "y": 0.9, "z": 0.05},
                        "next": {"ok": "DONE", "unreachable": "FAIL"},
                    }
                },
            }
            return f"```json\n{json.dumps(broken, indent=2)}\n```"
        return f"```json\n{json.dumps(oracle, indent=2)}\n```"

    return _complete


def main(argv: list[str] | None = None) -> int:
    gap_policy = _ensure_gap()
    p = argparse.ArgumentParser(description="Run Graph-as-Policy (GAP) on the calibrated SO-101 twin.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a workflow.json deterministically on the twin (zero LLM calls)")
    p_run.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    p_run.add_argument("--task", default="pick_place")
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--arm", choices=("left", "right"), default="left")
    p_run.add_argument("--placement", default="wide")

    p_cmp = sub.add_parser("compile", help="Run the outer LLM compile-and-repair loop on the twin")
    p_cmp.add_argument("--llm", choices=("mock", "claude"), default="mock")
    p_cmp.add_argument("--model", default="claude-sonnet-5-5")
    p_cmp.add_argument("--budget-usd", type=float, default=2.0)
    p_cmp.add_argument("--rounds", type=int, default=3)
    p_cmp.add_argument("--task", default="pick_place")
    p_cmp.add_argument("--seed", type=int, default=0)
    p_cmp.add_argument("--arm", choices=("left", "right"), default="left")
    p_cmp.add_argument("--save", type=Path, default=None, help="Optional path to save winning workflow.json")

    args = p.parse_args(argv)
    if args.cmd == "run":
        wf = json.loads(args.workflow.read_text())
        print(gap_policy.format_graph(wf))
        out = run_workflow_on_twin(wf, task=args.task, seed=args.seed, placement=args.placement, arm=args.arm)
        print()
        print(gap_policy.format_trace(out["execution"]))
        print(f"Twin task_success: {out['task_success']}")
        return 0 if out["task_success"] else 1

    if args.llm == "mock":
        complete_fn = _mock_complete_fn()
    else:
        from ..realrun.agents import Budget, ClaudeCoder

        ledger = Path(__file__).resolve().parents[2] / "runs" / "gap" / "claude_spend.json"
        coder = ClaudeCoder(Budget(args.budget_usd, ledger), model=args.model, effort="medium")
        complete_fn = lambda sys_p, msgs, lbl: coder.complete(sys_p, msgs, label=lbl)[1]

    res = compile_on_twin(
        task=args.task,
        seed=args.seed,
        arm=args.arm,
        max_rounds=args.rounds,
        complete_fn=complete_fn,
    )
    compiled = res["compiled"]
    for rnd in compiled.rounds:
        print(f"\n=== Round {rnd.round_index}: task_success={rnd.task_success} ===")
        if rnd.validation_error:
            print(rnd.validation_error)
        elif rnd.execution:
            print(gap_policy.format_trace(rnd.execution))
    if compiled.success and args.save and compiled.workflow:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(compiled.workflow, indent=2))
        print(f"\nSaved winning workflow to {args.save}")
    return 0 if compiled.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
