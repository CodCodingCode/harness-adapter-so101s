"""AMP1 sim episodes on the twin: AMP's robot server, gateway and agent, unchanged, over the SO-101 link client.

    .venv/bin/python scripts/amp1_sim.py --llm mock                      # free: scripted cells, no sandbox (any OS)
    .venv/bin/python scripts/amp1_sim.py --episodes 1                    # Claude; Linux only (AMP's bwrap sandbox)

Task: the twin's pick_place ("put the red cube on the green disk") unless --instruction is given; scored by the
twin's own predicate (never shown to the model). Arms start at the station's start pose (live_agent.START_Q_DEG).

Spend: each episode is capped by AMP itself (--cap-usd, default $3) and every turn is charged to the sim ledger
runs/sim/claude_spend.json, which has its own total cap (--budget-usd). More than 5 Claude episodes per call is
refused (ask the user first).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--llm", choices=("claude", "mock"), default="claude")
    ap.add_argument("--model", default="opus-5.5", help="an AMP model key (amp.agents.models)")
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--instruction", default="")
    ap.add_argument("--max-steps", type=int, default=3000, help="control steps (25 per second of motion)")
    ap.add_argument("--max-turns", type=int, default=120)
    ap.add_argument("--wall-s", type=float, default=1800.0)
    ap.add_argument("--cap-usd", type=float, default=3.0, help="per episode (AMP's max_cost_usd)")
    ap.add_argument("--budget-usd", type=float, default=10.0, help="total for the sim ledger")
    a = ap.parse_args(argv)
    if a.llm == "claude" and a.episodes > 5:
        print("refusing more than 5 Claude episodes per call (ask first)")
        return 2

    from so101_adapter.integrations.amp1 import runner
    from so101_adapter.integrations.amp1.mock import MockLLM
    from so101_adapter.integrations.amp1.twin_adapter import So101TwinAdapter
    from so101_adapter.realrun.live_agent import SIDES, START_Q_DEG
    from so101_adapter.twin import So101Twin

    out_root = ROOT / "runs" / "sim"
    ledger = None if a.llm == "mock" else runner.Ledger(out_root / "claude_spend.json", a.budget_usd)
    summary = []
    for i in range(a.episodes):
        seed = a.seed + i
        twin = So101Twin("pick_place", control_hz=25)
        instruction = a.instruction or "put the red cube on the green disk"

        def start_pose(tw):
            for s in SIDES:
                tw.set_arm_joints(s, np.radians(START_Q_DEG[s]), gripper=tw.rest_opening[s])

        adapter = So101TwinAdapter(twin, instruction, seed=seed, scene=start_pose,
                                   task_success=None if not a.instruction else (lambda tw: False))
        out = out_root / f"{time.strftime('%Y%m%d-%H%M%S')}_amp1_{a.llm}_seed{seed}"
        res = runner.run(adapter, out_dir=out, model=a.model, reasoning=a.reasoning, max_steps=a.max_steps,
                         max_turns=a.max_turns, wall_s=a.wall_s, max_cost_usd=a.cap_usd,
                         sandbox="none" if a.llm == "mock" else "auto", ledger=ledger,
                         llm=MockLLM() if a.llm == "mock" else None)
        s = {"seed": seed, **res.summary(), "twin_success": bool(res.link and res.link[0].get("success"))}
        summary.append(s)
        print(json.dumps(s, indent=1, default=str), flush=True)
        # the twin is freed by the link thread that rendered with it (runner._Worker.unload)
    if ledger is not None:
        print(f"sim ledger: ${ledger.spent:.2f} of ${ledger.cap_usd:.2f}")
    return 0 if all(not s["error"] for s in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
