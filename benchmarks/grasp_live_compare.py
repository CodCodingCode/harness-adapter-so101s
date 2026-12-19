"""Score the live grasp-source experiment: runs whose task began "#pg" (grasps only from plan_grasp, i.e. Depth
Anything 3 + Contact-GraspNet / top-down) against the same task without it (Claude picks the grasp).

    python benchmarks/grasp_live_compare.py [runs/real] [--since 20261204-170000]

Pass rate is the bridge's independent verdict (result.json harness_verdict), never the agent's own claim.
Only runs made by a bridge with the "#pg" switch count (run.json has grasp_mode)."""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from datetime import datetime
from pathlib import Path

STEP_FILES = ("aspire_steps.jsonl", "capx_calls.jsonl", "pyrua_calls.jsonl")


def _calls(run: Path) -> list[dict]:
    out = []
    for name in STEP_FILES:
        f = run / name
        if f.exists():
            for line in f.read_text().splitlines():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def _closes(calls: list[dict]) -> int:
    n = 0
    for c in calls:
        name, a = c.get("tool") or c.get("call"), c.get("args") or c.get("input") or {}
        if name == "move_sequence" and isinstance(a, dict):
            n += _closes([{"tool": s.get("action"), "input": s} for s in a.get("steps") or [] if isinstance(s, dict)])
        elif name == "gripper" and isinstance(a, dict) and float(a.get("opening", 1)) <= 0.1:
            n += 1
        elif name == "gripper_arms" and isinstance(a, dict):
            n += sum(float(a.get(k, 1)) <= 0.1 for k in ("left_opening", "right_opening"))
    return n


def score(run: Path) -> dict | None:
    meta, res = run / "run.json", run / "result.json"
    if not meta.exists() or not res.exists():
        return None
    m, r = json.loads(meta.read_text()), json.loads(res.read_text())
    if "grasp_mode" not in m or not m.get("live"):
        return None
    calls = _calls(run)
    names = [c.get("tool") or c.get("call") for c in calls]
    gate = r.get("grasp_gate") or []
    start = datetime.strptime(run.name[:15], "%Y%m%d-%H%M%S")
    return {"run": run.name, "task": m["task"], "mode": m["grasp_mode"], "model": m.get("model"),
            "verdict": r.get("harness_verdict") or "unknown", "claimed": bool((r.get("result") or {}).get("success")),
            "cost": float(r.get("cost_usd") or 0), "seconds": res.stat().st_mtime - start.timestamp(),
            "steps": len(calls), "closes": _closes(calls), "plan_grasp": names.count("plan_grasp"),
            "gate_refused": sum(not g["allowed"] for g in gate),
            "sources": [g["source"] for g in gate if g["allowed"]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="runs/real")
    ap.add_argument("--since", default="", help="only runs whose folder name sorts at or after this")
    args = ap.parse_args()
    rows = [s for p in sorted(Path(args.root).iterdir()) if p.is_dir() and p.name >= args.since
            for s in [score(p)] if s]
    if not rows:
        print("no runs with grasp_mode yet (needs a bridge with the #pg switch)")
        return
    for s in rows:
        print(f"{s['run']}  {s['mode']:<15} {s['verdict']:<7} claimed={'Y' if s['claimed'] else 'n'} "
              f"closes={s['closes']} plan_grasp={s['plan_grasp']} refused={s['gate_refused']} "
              f"src={','.join(s['sources']) or '-'} {s['seconds']:.0f}s ${s['cost']:.3f}  {s['task'][:50]}")
    groups = defaultdict(list)
    for s in rows:
        groups[(s["task"], s["mode"])].append(s)
    print("\n" + f"{'task':<40} {'mode':<15} {'n':>2} {'pass':>5} {'fail':>4} {'unk':>3} {'closes':>6} "
          f"{'secs':>5} {'$':>6}")
    for (task, mode), ss in sorted(groups.items()):
        v = [s["verdict"] for s in ss]
        print(f"{task[:40]:<40} {mode:<15} {len(ss):>2} {v.count('pass'):>5} {v.count('fail'):>4} "
              f"{len(ss) - v.count('pass') - v.count('fail'):>3} {st.mean(s['closes'] for s in ss):>6.1f} "
              f"{st.median(s['seconds'] for s in ss):>5.0f} {st.mean(s['cost'] for s in ss):>6.3f}")


if __name__ == "__main__":
    main()
