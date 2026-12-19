"""PyRUA-Lean sim episodes on the Mac: the live code path (RealExecutor, sandboxed cells, the agent loop) with the
MuJoCo twin as the station. Task: the twin's pick_place ("put the red cube on the green disk"), judged by the twin's
own predicate (never shown to Claude).

    .venv/bin/python scripts/pyrua_sim.py --llm mock                 # free: the mock coder's fixed cells
    .venv/bin/python scripts/pyrua_sim.py --episodes 1 --seed 0      # Claude (costs; ledger runs/sim/claude_spend.json)

Spend: each run is capped (--cap-usd, default $1) and the sim ledger has its own total cap (--budget-usd, default
$3). More than 5 Claude episodes in one call is refused (the user approved up to 5 for testing, 2026-12-04).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def locate_with(coder, ex, description: str, height_m: float = 0.0, camera: str = "overhead") -> list[float]:
    """The bridge's locate(): Claude points at the object; the pixel is projected onto z = height_m."""
    from so101_adapter.realrun.live_agent import _jpeg_block

    rgb = ex.frames().get(camera)
    if rgb is None:
        raise ValueError(f"no {camera} frame")
    _, text = coder.complete(
        "You locate objects in a 640x480 robot camera image. Reply with only JSON: {\"u\": <pixel x>, \"v\": "
        "<pixel y>} at the centre of the object, or {\"visible\": false}.",
        [{"role": "user", "content": [_jpeg_block(rgb), {"type": "text", "text": f"Where is: {description}?"}]}],
        label="pyrua:locate pixel")
    m = re.search(r"\{.*\}", text, re.S)
    found = json.loads(m.group(0)) if m else {}
    if "u" not in found:
        raise ValueError(f"{description!r} is not visible in the {camera} camera")
    return ex.pixel_to_3d(camera, float(found["u"]), float(found["v"]), height_m)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--llm", choices=("claude", "mock"), default="claude")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-cells", type=int, default=40)
    ap.add_argument("--cap-usd", type=float, default=1.0, help="per episode")
    ap.add_argument("--budget-usd", type=float, default=3.0, help="total for the sim ledger")
    a = ap.parse_args(argv)
    if a.llm == "claude" and a.episodes > 5:
        print("refusing more than 5 Claude episodes per call (ask first)")
        return 2

    from so101_adapter.realrun import gripper
    from so101_adapter.realrun.agents import Budget, ClaudeCoder, MockCoder
    from so101_adapter.realrun.live_agent import SIDES, START_Q_DEG, RealExecutor
    from so101_adapter.realrun.pyrua_agent import pyrua_agent
    from so101_adapter.realrun.twin_station import TwinStation

    out_root = ROOT / "runs" / "sim"
    budget = Budget(a.budget_usd, out_root / "claude_spend.json")
    summary = []
    for i in range(a.episodes):
        seed = a.seed + i
        station = TwinStation("pick_place", seed=seed)
        start_q = {s: np.radians(START_Q_DEG[s]) for s in SIDES}
        ex = RealExecutor(gripper.rig_model(), station.grabber, start_q=start_q, enabled=SIDES)
        ex.console = lambda line: print(line, flush=True)
        station.attach(ex, start_q)
        coder = MockCoder() if a.llm == "mock" else ClaudeCoder(budget, model=a.model, effort=a.effort)
        log_dir = out_root / f"{time.strftime('%Y%m%d-%H%M%S')}_pyrua_sim_seed{seed}"
        log_dir.mkdir(parents=True, exist_ok=True)
        task = station.language
        print(f"=== episode {i + 1}/{a.episodes}: seed {seed}: {task!r} ({'mock' if a.llm == 'mock' else a.model})")
        t0 = time.monotonic()
        try:
            for line in ex.safe_start():
                print(line)
            res = pyrua_agent(ex, task, coder, log_dir, max_cells=a.max_cells, run_cap_usd=a.cap_usd,
                              locate_fn=lambda d, h=0.0, c="overhead": locate_with(coder, ex, d, h, c))
            status = "finished"
        except Exception as exc:
            import traceback

            traceback.print_exc()
            res, status = {}, f"failed: {type(exc).__name__}: {exc}"
        try:
            ex.drain(timeout=30)
        except Exception:
            pass
        time.sleep(0.5)
        ok = station.success()
        station.close()
        rec = {"seed": seed, "task": task, "status": status, "twin_success": ok,
               "claimed": res.get("success"), "cells": res.get("cells"), "robot_calls": res.get("robot_calls"),
               "summary": res.get("summary"), "cost_usd": round(getattr(coder, "cost", 0.0), 4),
               "wall_s": round(time.monotonic() - t0, 1)}
        (log_dir / "result.json").write_text(json.dumps({**rec, "result": res, "motions": ex.log}, indent=1,
                                                        default=str))
        print("=== " + json.dumps(rec))
        summary.append(rec)
    n_ok = sum(r["twin_success"] for r in summary)
    print(f"=== {n_ok}/{len(summary)} episodes succeeded (twin predicate); "
          f"spent ${sum(r['cost_usd'] for r in summary):.2f}; sim ledger ${budget.spent:.2f} of ${budget.cap_usd:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
