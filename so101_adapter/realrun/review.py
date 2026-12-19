"""Failure review: after a run that did not verifiably succeed, a second Claude that did NOT run it reads the run's log
and proposes changes to the skill library.

It differs from the run's own skill notes (live_agent._propose_skills), which the run's model writes about itself:
the reviewer sees only the record (task, every tool call and its reply, the motions, the independent verdict from
tools/verify.py, before/after overhead images and the current skill files) and is asked to organise what it finds
around the skill files and the object's geometry (the Controlled Study found feedback organised that way helps most).

Output, never loaded into a run until the user promotes it (skills/README.md):
  <run>/review.md
  skills/proposed/<run>.review.md

Cost: one call per reviewed run, text plus two small images, on SO101_REVIEW_MODEL (default Sonnet 5.5) at low
effort: ~10-15k input tokens, a few cents. It is charged to the bridge's spend ledger and refused like any other call
when the ledger's cap is reached. Settings:
  SO101_REVIEW=failures (default: runs whose verdict is not "pass") | all | 0 (off)
  SO101_REVIEW_MODEL=claude-sonnet-5-5
  SO101_REVIEW_MAX_USD=0.25   a run whose estimated review cost is above this is not reviewed

By hand (no robot; --dry-run prints the prompt size and estimated cost without calling Claude):
  python -m so101_adapter.realrun.review runs/real/<run> [--dry-run] [--force]
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

from .live_agent import SKILLS_DIR

DIGEST_MAX_CHARS = 45000          # ~11k tokens of log; older steps are cut first
STEP_RESULT_CHARS = 400
CHARS_PER_TOKEN = 3.5
IMAGE_TOKENS = 1600               # one 640x480 JPEG
OUTPUT_TOKENS_EST = 2500

REVIEW_SYSTEM = (
    "You review a finished run of a real two-arm SO-101 robot (5-DoF arms, Fin-Ray grippers, an overhead and two "
    "wrist cameras, no depth camera) driven by another AI agent through tools. You did not run it. Work only from "
    "the record: the task, the tool calls with their replies, the motions, an independent verdict measured from the "
    "cameras and grippers (separate from what the agent claimed), and overhead images from the start and the end.\n\n"
    "Find why the run did not (verifiably) succeed and what a later run should do differently. Organise the answer "
    "around the SKILL FILES and the OBJECT'S GEOMETRY (size, shape, where it was, how the jaws met it): that is "
    "what the next run's agent reads. Rules for proposals: each one names the skill file to change (or a new file), "
    "says add / change / delete, and gives the evidence from THIS run (step numbers and the numbers seen). No "
    "universal claims, no hard limits or give-up rules, nothing the record does not support. Problems with the "
    "harness or tools themselves (a wrong reading, a refusal that looks wrong) go in their own section: they are "
    "not skills.\n\n"
    "Reply in Markdown with exactly these sections:\n"
    "## What happened\n(5 lines at most: the attempt in order, and where it went wrong, with step numbers)\n"
    "## Root cause\n(one or two causes, each with its evidence; say how sure you are)\n"
    "## Proposed skill changes\n(one bullet per change: `file.md` - add/change/delete - the text - evidence)\n"
    "## Harness or tool issues\n(or 'none')\n")


def _read(p: Path, limit: int | None = None) -> str:
    try:
        t = p.read_text(errors="replace")
    except OSError:
        return ""
    return t if limit is None or len(t) <= limit else t[:limit] + f"\n[... {len(t) - limit} more characters cut]"


def _steps(log_dir: Path) -> list[str]:
    rows = []
    for name in ("aspire_steps.jsonl", "capx_calls.jsonl"):
        for line in _read(log_dir / name).splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            res = str(r.get("result", r.get("reply", "")))
            if len(res) > STEP_RESULT_CHARS:
                res = res[:STEP_RESULT_CHARS] + " [...]"
            args = json.dumps(r.get("input", r.get("args", {})))[:300]
            rows.append(f"[{r.get('step', '?')}] {r.get('tool', r.get('call', '?'))}({args}) -> {res}")
    return rows


def skill_files() -> str:
    files = sorted(f for f in SKILLS_DIR.glob("*.md") if f.name.lower() != "readme.md") if SKILLS_DIR.is_dir() else []
    return "\n\n".join(f"### skills/{f.name}\n{f.read_text().strip()}" for f in files) or "(no skill files)"


def digest(log_dir: Path) -> str:
    """The run's record as text, newest steps kept when it is too long."""
    log_dir = Path(log_dir)
    run = _read(log_dir / "run.json", 2000)
    result = {}
    try:
        result = json.loads(_read(log_dir / "result.json") or "{}")
    except ValueError:
        pass
    motions = result.pop("motions", []) if isinstance(result, dict) else []
    head = [f"# Run {log_dir.name}", "## run.json", run, "## Result (what the harness recorded; the agent's claim is "
            "result.done / success)", json.dumps(result, indent=1, default=str)[:3000]]
    verify = _read(log_dir / "verify.json", 6000)
    head += ["## Independent verdict (tools/verify.py, measured; not the agent's claim)", verify or "(none)"]
    for name in ("aspire_done.json", "error.txt"):
        t = _read(log_dir / name, 3000)
        if t:
            head += [f"## {name}", t]
    for p in sorted(log_dir.glob("aspire_program*.py")) + sorted(log_dir.glob("capx_program.py")):
        head += [f"## {p.name}", _read(p, 6000)]
    mot = "\n".join(f"- {m.get('what')} ({m.get('rows')} rows)" for m in motions[-60:])
    tail = ["## Motions sent to the station (last 60)", mot or "(none)", "## Skill library at review time",
            skill_files()]
    steps = _steps(log_dir)
    fixed = sum(len(x) + 1 for x in head + tail)
    budget = max(4000, DIGEST_MAX_CHARS - fixed)
    kept, used = [], 0
    for s in reversed(steps):
        if used + len(s) + 1 > budget:
            break
        kept.append(s)
        used += len(s) + 1
    kept.reverse()
    cut = len(steps) - len(kept)
    body = ["## Tool calls (step, call, reply)" + (f" - the first {cut} steps cut for length" if cut else ""),
            "\n".join(kept) or "(no tool calls recorded)"]
    return "\n\n".join(head + body + tail)


def _images(log_dir: Path) -> list[dict]:
    out = []
    for name, label in (("verify_before.jpg", "overhead at the start"), ("verify_after.jpg", "overhead at the end")):
        p = Path(log_dir) / name
        if p.exists():
            out += [{"type": "text", "text": label + ":"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(p.read_bytes()).decode()}}]
    return out


def estimate_usd(text: str, n_images: int, model: str) -> float:
    from .agents import PRICES

    p_in, p_out, _, _ = PRICES[model]
    tokens_in = (len(REVIEW_SYSTEM) + len(text)) / CHARS_PER_TOKEN + n_images * IMAGE_TOKENS
    return (tokens_in * p_in + OUTPUT_TOKENS_EST * p_out) / 1e6


def should_review(log_dir: Path, mode: str | None = None) -> tuple[bool, str]:
    mode = (mode or os.environ.get("SO101_REVIEW", "failures")).lower()
    if mode in ("0", "off", "no", "false"):
        return False, "review off (SO101_REVIEW=0)"
    if mode == "all":
        return True, "review all runs"
    try:
        verdict = json.loads((Path(log_dir) / "verify.json").read_text()).get("verdict")
    except (OSError, ValueError):
        verdict = None
    if verdict == "pass":
        return False, "verified success: not reviewed (SO101_REVIEW=all to review every run)"
    return True, f"verdict {verdict or 'missing'}"


def review_run(log_dir: Path, coder, *, max_usd: float | None = None, write_proposed: bool = True) -> Path | None:
    """Review one run with ``coder`` (agents.ClaudeCoder or a test double with .complete(system, messages, label)).
    Returns the written review path, or None when skipped (too costly). Raises on API errors."""
    log_dir = Path(log_dir)
    text = digest(log_dir)
    images = _images(log_dir)
    model = getattr(coder, "model", "claude-sonnet-5-5")
    max_usd = float(os.environ.get("SO101_REVIEW_MAX_USD", "0.25")) if max_usd is None else max_usd
    from .agents import PRICES

    if model in PRICES:
        est = estimate_usd(text, len(images) // 2, model)
        if est > max_usd:
            (log_dir / "review_skipped.txt").write_text(f"estimated ${est:.3f} > SO101_REVIEW_MAX_USD ${max_usd:.2f}\n")
            return None
    messages = [{"role": "user", "content": [{"type": "text", "text": text}] + images +
                 [{"type": "text", "text": "Review this run."}]}]
    _, answer = coder.complete(REVIEW_SYSTEM, messages, label="review")
    try:
        task = json.loads(_read(log_dir / "run.json") or "{}").get("task", "?")
    except ValueError:
        task = "?"
    head = (f"# Failure review of run {log_dir.name}\n\n- task: {task}\n- reviewer: {model} (did not run it)\n"
            f"- run folder: runs/real/{log_dir.name}\n- status: proposed (not loaded into runs until the user promotes "
            f"it)\n\n")
    out = head + (answer or "").strip() + "\n"
    (log_dir / "review.md").write_text(out)
    if write_proposed:
        (SKILLS_DIR / "proposed").mkdir(parents=True, exist_ok=True)
        (SKILLS_DIR / "proposed" / f"{log_dir.name}.review.md").write_text(out)
    return log_dir / "review.md"


def review_in_background(log_dir: Path, make_coder, say=print) -> None:
    """After a bridge run: review it in a thread if should_review says so. ``make_coder(model)`` -> a coder, or None
    when there is no real model (mock runs). Every failure only logs (the run is already over)."""
    import threading

    ok, why = should_review(log_dir)
    if not ok:
        return

    def work():
        try:
            coder = make_coder(os.environ.get("SO101_REVIEW_MODEL", "claude-sonnet-5-5"))
            if coder is None:
                return
            p = review_run(log_dir, coder)
            cost = getattr(coder, "cost", 0.0)
            say(f"failure review ({why}): {p or 'skipped, too costly'} (${cost:.3f})")
        except Exception as e:
            (Path(log_dir) / "review_error.txt").write_text(f"{type(e).__name__}: {e}\n")
            say(f"failure review failed for {Path(log_dir).name}: {type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True, name="failure-review").start()


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="print the prompt size and estimated cost; no API call")
    ap.add_argument("--force", action="store_true", help="review even a verified success")
    ap.add_argument("--model", default=os.environ.get("SO101_REVIEW_MODEL", "claude-sonnet-5-5"))
    ap.add_argument("--cap", type=float, default=10.0, help="the spend ledger's cap (USD), as the bridge's")
    a = ap.parse_args(argv)
    text = digest(a.run)
    n_img = len(_images(a.run)) // 2
    est = estimate_usd(text, n_img, a.model)
    ok, why = should_review(a.run, "all" if a.force else None)
    print(f"{a.run.name}: {len(text)} chars + {n_img} images, ~${est:.3f} on {a.model}; {why}")
    if a.dry_run or not ok:
        return 0
    from .agents import Budget, ClaudeCoder

    root = Path(__file__).resolve().parents[2] / "runs" / "real"
    coder = ClaudeCoder(Budget(a.cap, root / "claude_spend.json"), model=a.model, effort="low", max_tokens=6000)
    print(review_run(a.run, coder), f"(${coder.cost:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
