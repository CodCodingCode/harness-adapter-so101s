"""PyRUA-Lean on the real SO-101 arms: Claude writes Python cells against `robo`; images only when a cell asks.

PyRUA-Lean (DAGroup-PKU/PyRUA-Lean, arXiv 2610.01939, Apache-2.0) is used unmodified: its ``ArmToolkit`` ("cells"
arm: one persistent `python` tool plus `finish`), its sandbox guards, its contract text and its API-reference
renderer. What is ours: the robot (integrations/pyrua/so101_pyrua_robot.py), the OS sandbox the cell process runs
in, and this loop, which calls Claude through the bridge's coder (spend ledger, per-run cap, the page's model and
effort) instead of the repo's Codex / Claude Code runtimes.

    bridge thread (this file)                     sandboxed cell process (integrations/pyrua/cell_server.py)
    Claude <-> python / finish tool calls  --->   ArmToolkit executes the cell; robo.* calls come back here
    Dispatcher runs each robo.* call on    <---   as JSON lines; their results go back the same way
    RealExecutor (every safety check)

Sandbox (SO101_PYRUA_SANDBOX, default auto): macOS sandbox-exec (no network, writes only in the run's scratch
folder); WSL on the Windows laptop: user-space bubblewrap (no network, no home directory, read-only system); Linux:
bubblewrap; anything else is refused unless SO101_ALLOW_UNSANDBOXED=1.
"""

from __future__ import annotations

import base64
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .live_agent import CAMS, ROBOT_BRIEF, RunAborted, _look_content, _show_reasoning, skill_library

ROOT = Path(__file__).resolve().parents[2]                       # harness-adapter-so101s
CODE_DIR = ROOT / "so101_adapter" / "integrations" / "pyrua"
PYRUALEAN_SRC = Path(os.environ.get("PYRUALEAN_SRC") or ROOT.parent / "third_party" / "PyRUA-Lean" / "src")
CODE_FILES = ("cell_server.py", "so101_pyrua_robot.py", "bwrap_launch.sh")

MAX_CELLS = 40            # user, 2026-12-04: 40 cells, 30 min, $1 per run
RUN_CAP_USD = 1.0
BUDGET_S = 1800
FINISH_ALLOWANCE = 5      # model turns past the cell budget (to call finish), as the repo's TURN_ALLOWANCE
CELL_SILENCE_S = 300.0    # a cell that neither calls the robot nor ends for this long is killed (session restarts)
MAX_TEXT_CHARS = 20_000   # = pyrualean.arms.MAX_TEXT_CHARS

WSL_DISTRO = os.environ.get("SO101_WSL_DISTRO", "Ubuntu-22.04")
WSL_USER = os.environ.get("SO101_WSL_USER", "robot")


def _pyrualean():
    for p in (str(PYRUALEAN_SRC), str(CODE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if not (PYRUALEAN_SRC / "pyrualean" / "arms.py").is_file():
        raise RuntimeError(f"PyRUA-Lean not found at {PYRUALEAN_SRC} (set PYRUALEAN_SRC, or clone "
                           "https://github.com/DAGroup-PKU/PyRUA-Lean into robots/harness/third_party)")
    import pyrualean.arms as arms
    import pyrualean.prompt as prompt
    import so101_pyrua_robot as robot

    return arms, prompt, robot


# ------------------------------------------------------------------------------------------------ prompt
ROBOT_WORDS = {
    "robot_blurb": "a real two-arm SO-101 robot on a wooden table",
    "cls": "So101Robot",
    "svc": ", a SAM3 segmentation service, a depth-and-grasp planner (Depth Anything 3, Contact-GraspNet) and a "
           "vision-model pointer",
    "svc_nl": ", a SAM3\nsegmentation service, a depth-and-grasp planner (Depth Anything 3, Contact-GraspNet) and a "
              "vision-model pointer",
    "show_examples": "`robo.show('overhead')` or `robo.show('right_wrist')`",
    "scoring": "final",
}

# The repo's contract is written for simulators; these sentences say the same for the real table. Each must occur
# exactly once (as the repo's own VLA_REFERENCE_EDITS), so an upstream wording change fails loudly here.
CONTRACT_EDITS = (
    ("bound to the live simulator", "bound to the real robot"),
    ("Success is judged by the benchmark from the final scene, after the episode\n  has ended.",
     "Success is judged by an independent check of the final scene (cameras and\n  measurements), after the run has "
     "ended."),
    ("; the episode also ends\n  after 0 simulator steps.", "; the run also ends after\n  {minutes} minutes of wall "
                                                             "clock in total (your thinking included)."),
    ("the shell to reach\nthe simulator", "the shell to reach\nthe robot"),
)

SKILL_NOTE = ("The skill notes below come from the tool-calling harnesses on this same robot. Their tool names map to "
              "`robo` like this: move_tool = robo.move_to, move_arms = robo.move_arms, gripper = robo.set_gripper, "
              "gripper_arms = robo.set_grippers, look = robo.show / robo.state, localize_object = robo.segment, "
              "pixel_to_3d = robo.back_project, preview_move = robo.preview_move, locate / refine / plan_grasp / "
              "find_color = the robo methods of the same name.")


def system_prompt(max_cells: int = MAX_CELLS, budget_s: int = BUDGET_S) -> str:
    arms, prompt, robot = _pyrualean()
    text = arms.arm_contract("cells", budget_s=budget_s, max_env_steps=0, max_programs=None, images="on-demand",
                             feedback="rich", budget_mode="calls", robot=ROBOT_WORDS)
    for old, new in CONTRACT_EDITS:
        if text.count(old) != 1:
            raise RuntimeError(f"PyRUA-Lean's contract changed: {old!r} occurs {text.count(old)} times")
        text = text.replace(old, new.format(minutes=budget_s // 60))
    reference = prompt.api_reference(robot.So101Robot)
    knowledge = "# Operating knowledge for this robot (facts, no task recipes)\n\n" + ROBOT_BRIEF.strip()
    skills = skill_library().strip()
    if skills:
        knowledge += "\n\n" + SKILL_NOTE + "\n" + skills
    return "\n\n".join([text.rstrip(), "# API reference (the `robo` object)\n\n" + reference, knowledge])


def tool_specs() -> list[dict]:
    """The repo's two tools of the cells arm, with additionalProperties closed for strict tool use."""
    arms, _, _ = _pyrualean()
    from types import SimpleNamespace

    specs = arms.ArmToolkit.get_tools_spec(SimpleNamespace(arm="cells", max_programs=None))
    for s in specs:
        s["input_schema"] = {**s["input_schema"], "additionalProperties": False}
    return specs


def task_card(task: str) -> str:
    return (f"# Task\n\n{task}\n\nThe current images of the cameras are attached (overhead full size, wrist cameras "
            "half size), with the commanded state.  Start with the `python` tool.")


# ------------------------------------------------------------------------------------------------ robot calls
class Dispatcher:
    """Runs one ``robo.*`` primitive from the cell process on the RealExecutor; returns a JSON-able dict."""

    def __init__(self, ex, locate_fn=None):
        self.ex, self.locate_fn = ex, locate_fn
        self.overlay: bytes | None = None
        self.previews: list[bytes] = []

    def __call__(self, name: str, kw: dict):
        ex = self.ex
        if name == "state":
            return ex.state()
        if name == "artifact":
            return {"b64": base64.b64encode(self._artifact(str(kw.get("name")))).decode()}
        if name == "find_color":
            return {"blobs": ex.find_color(kw["camera"], kw["color"])}
        if name == "back_project":
            return {"xyz": ex.pixel_to_3d(kw["camera"], kw["u"], kw["v"], kw.get("height_m", 0.0))}
        if name == "locate":
            if self.locate_fn is None:
                raise ValueError("locate is not available in this run")
            return {"xyz": list(self.locate_fn(kw["description"], kw.get("height_m", 0.0), kw.get("camera", "overhead")))}
        if name == "segment":
            res = ex.localize_object(kw["description"], kw.get("camera", "overhead"), kw.get("height_m", 0.01))
            cam, rgb, found = ex._last_localize
            img = np.asarray(rgb, float).copy()
            tints = ([255, 0, 0], [0, 160, 255], [255, 200, 0])
            for i, f in enumerate(found):
                m = np.asarray(f["_mask"], bool)
                img[m] = img[m] * 0.45 + np.array(tints[i % 3], float) * 0.55
            self.overlay = _jpeg(img.astype(np.uint8))
            return res
        if name == "refine":
            return {"xyz": ex.refine(kw["arm"], kw["color"], kw["height_m"], kw.get("near_xy"))}
        if name == "plan_grasp":
            return ex.plan_grasp(kw["arm"], kw["near_xy"], kw.get("color"), kw.get("method", "both"),
                                 kw.get("description"))
        if name == "move_to":
            return self._motion(ex.move_tool(kw["arm"], kw["x"], kw["y"], kw["z"], kw.get("pitch_deg", 90.0),
                                             kw.get("yaw_deg"), kw.get("tip", "center")))
        if name == "move_arms":
            return self._motion(ex.move_arms(kw["left"], kw["right"]))
        if name == "home":
            return self._motion(ex.home(kw["arm"]))
        if name == "set_gripper":
            return self._grip(ex.gripper(kw["arm"], kw["opening"]))
        if name == "set_grippers":
            return self._grip(ex.gripper_arms(kw["left"], kw["right"]))
        if name == "preview_move":
            res = ex.preview_move(kw["arm"], kw["x"], kw["y"], kw["z"], kw.get("pitch_deg", 90.0), kw.get("yaw_deg"),
                                  kw.get("tip", "center"), kw.get("opening"))
            imgs = ex.preview_images() if (res.get("ok") or res.get("end")) else []
            self.previews = [_jpeg(img) for _, img in imgs]
            return {"would_run": bool(res.get("ok")), "message": str(res.get("would", "")), "report": res}
        if name == "preview_count":
            return {"count": len(self.previews)}
        raise ValueError(f"unknown robot call {name!r}")

    def _artifact(self, name: str) -> bytes:
        if name in CAMS:
            rgb = self.ex.frames().get(name)
            if rgb is None:
                raise ValueError(f"no frame from the {name} camera")
            return _jpeg(rgb)
        if name == "segment_overlay":
            if self.overlay is None:
                raise ValueError("no segment() call yet")
            return self.overlay
        if name.startswith("preview_") and name[8:].isdigit() and int(name[8:]) < len(self.previews):
            return self.previews[int(name[8:])]
        raise ValueError(f"no image {name!r}")

    def _positions(self) -> tuple[dict, dict]:
        st = self.ex.state()
        return ({a: d["commanded_tool_xyz_m"] for a, d in st.items()},
                {a: d["measured_tool_xyz_m"] for a, d in st.items() if d.get("measured_tool_xyz_m")})

    def _motion(self, out: str) -> dict:
        cmd, meas = self._positions()
        return {"ok": not str(out).startswith("REFUSED"), "message": str(out), "commanded_xyz": cmd,
                "measured_xyz": meas}

    def _grip(self, out: str) -> dict:
        st = self.ex.state()
        return {"ok": not str(out).startswith("REFUSED"), "message": str(out),
                "opening": {a: d["measured_gripper"] for a, d in st.items() if d.get("measured_gripper") is not None}}


def _jpeg(rgb: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, np.uint8)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ the sandbox
def sandbox_mode() -> str:
    mode = os.environ.get("SO101_PYRUA_SANDBOX", "auto")
    if mode == "auto":
        mode = {"darwin": "macos", "win32": "wsl", "linux": "bwrap"}.get(sys.platform, "refuse")
    if mode == "none" and os.environ.get("SO101_ALLOW_UNSANDBOXED") != "1":
        mode = "refuse"
    return mode


def _wsl_home() -> str:
    return f"/home/{WSL_USER}"


def stage_into_wsl() -> None:
    """Copy the cell code and PyRUA-Lean into WSL (~/so101/pyrua): the laptop's WSL has no /mnt/c automount."""
    unc = Path(rf"\\wsl.localhost\{WSL_DISTRO}\home\{WSL_USER}\so101\pyrua")
    code, src = unc / "code", unc / "src" / "pyrualean"
    code.mkdir(parents=True, exist_ok=True)
    for f in CODE_FILES:
        shutil.copyfile(CODE_DIR / f, code / f)
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(PYRUALEAN_SRC / "pyrualean", src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def launch_command(workdir: Path) -> list[str]:
    """The argv that starts cell_server.py in this platform's sandbox (refuses where there is none)."""
    mode = sandbox_mode()
    if mode == "macos":
        from .sandbox import PROFILE

        return ["/usr/bin/sandbox-exec", "-p", PROFILE.format(workdir=workdir), sys.executable, "-I",
                str(CODE_DIR / "cell_server.py"), str(PYRUALEAN_SRC), str(workdir / "ws")]
    if mode == "bwrap":
        bwrap = os.environ.get("SO101_BWRAP") or shutil.which("bwrap") or str(Path.home() / "so101/bin/bwrap")
        return ["sh", str(CODE_DIR / "bwrap_launch.sh"), bwrap, sys.executable, str(CODE_DIR), str(PYRUALEAN_SRC)]
    if mode == "wsl":
        stage_into_wsl()
        h = _wsl_home()
        py = os.environ.get("SO101_PYRUA_WSL_PYTHON", f"{h}/so101/.venv-vision/bin/python")
        return ["wsl.exe", "-d", WSL_DISTRO, "-u", WSL_USER, "--", "sh", f"{h}/so101/pyrua/code/bwrap_launch.sh",
                f"{h}/so101/bin/bwrap", py, f"{h}/so101/pyrua/code", f"{h}/so101/pyrua/src"]
    if mode == "none":
        return [sys.executable, "-I", str(CODE_DIR / "cell_server.py"), str(PYRUALEAN_SRC), str(workdir / "ws")]
    raise RuntimeError(f"PyRUA runs model-written Python and there is no sandbox for {sys.platform} here "
                       "(SO101_PYRUA_SANDBOX=macos|wsl|bwrap); refusing")


class CellSession:
    """One sandboxed cell process: persistent namespace for the run; robot calls answered by ``dispatch``."""

    def __init__(self, dispatch, log_dir: Path, *, task: str, max_cells: int, say=None, command=None):
        self.dispatch, self.log_dir, self.say = dispatch, Path(log_dir), say or (lambda line: None)
        self.task, self.max_cells = task, max_cells
        self._command = command
        self.calls = 0
        self._start()

    def _start(self) -> None:
        from .sandbox import _scratch

        self.workdir = Path(tempfile.mkdtemp(prefix="so101-pyrua-", dir=_scratch())).resolve()
        (self.workdir / "ws").mkdir()
        cmd = self._command(self.workdir) if self._command else launch_command(self.workdir)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONUTF8": "1",
               **({"SYSTEMROOT": os.environ["SYSTEMROOT"]} if "SYSTEMROOT" in os.environ else {})}
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8", bufsize=1, env=env, cwd=str(self.workdir))
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump_out, daemon=True, name="pyrua-out").start()
        threading.Thread(target=self._pump_err, daemon=True, name="pyrua-err").start()
        self._send({"op": "init", "task": self.task, "max_cells": self.max_cells, "images": "on-demand",
                    "feedback": "rich"})

    def _pump_out(self) -> None:
        for line in self.proc.stdout:
            line = line.strip()
            if line:
                try:
                    self._q.put(json.loads(line))
                except ValueError:
                    self._q.put({"noise": line})
        self._q.put(None)

    def _pump_err(self) -> None:
        with open(self.log_dir / "pyrua_cell_stderr.log", "a", encoding="utf-8") as f:
            for line in self.proc.stderr:
                f.write(line)
                f.flush()

    def _send(self, obj: dict) -> None:
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _stderr_tail(self) -> str:
        p = self.log_dir / "pyrua_cell_stderr.log"
        return p.read_text(encoding="utf-8", errors="replace")[-1500:] if p.exists() else ""

    def tool(self, name: str, args: dict) -> dict:
        """Run one tool call (python / finish) to the end; returns {"result": {...}, "images": [b64...]}."""
        self._send({"op": "tool", "name": name, "input": args})
        while True:
            try:
                msg = self._q.get(timeout=CELL_SILENCE_S)
            except queue.Empty:
                self.restart()
                return {"result": {"error": f"the cell ran {CELL_SILENCE_S:.0f} s without calling the robot or "
                                            "ending, so the session was RESTARTED: every variable, function and "
                                            "import from earlier cells is gone (the robot did not move)"},
                        "images": []}
            if msg is None:
                tail = self._stderr_tail()
                raise RuntimeError(f"the PyRUA cell process ended (exit {self.proc.poll()}): {tail}")
            if "noise" in msg:
                continue
            if "reply" in msg:
                return msg["reply"]
            self.calls += 1
            call, kw = msg.get("call"), msg.get("kwargs") or {}
            try:
                reply = {"result": self.dispatch(call, kw)}
            except RunAborted:
                self._send({"aborted": True})
                raise
            except Exception as exc:
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            with open(self.log_dir / "pyrua_calls.jsonl", "a") as f:
                f.write(json.dumps({"t": round(time.time(), 2), "call": call, "kwargs": kw,
                                    "reply": _short(reply)}, default=str) + "\n")
            if call not in ("artifact", "state", "preview_count"):
                shown = reply.get("error") or _short(reply.get("result"))
                self.say(f"  robo.{call}({json.dumps(kw, default=str)[1:-1][:160]})  ->  "
                         f"{'ERROR ' if 'error' in reply else ''}{str(shown)[:200]}")
            self._send(reply)

    def restart(self) -> None:
        self.close()
        self._start()

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self._send({"op": "quit"})
                self.proc.wait(timeout=5)
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.kill()
        shutil.rmtree(self.workdir, ignore_errors=True)


def _short(value) -> object:
    if isinstance(value, dict) and "b64" in value:
        return {"b64_bytes": len(value["b64"])}
    text = json.dumps(value, default=str)
    return value if len(text) <= 600 else text[:600] + "..."


# ------------------------------------------------------------------------------------------------ the loop
def _reply_blocks(reply: dict) -> tuple[str, list]:
    text = json.dumps(reply.get("result") or {}, indent=1, ensure_ascii=False, default=str)
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n[truncated]"
    blocks: list = [{"type": "text", "text": text}]
    for b64 in reply.get("images") or []:
        media = "image/png" if base64.b64decode(b64[:12]).startswith(b"\x89PNG") else "image/jpeg"
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": b64}})
    return text, blocks


def pyrua_agent(ex, task: str, coder, log_dir: Path, *, locate_fn=None, status=None, max_cells: int = MAX_CELLS,
                run_cap_usd: float = RUN_CAP_USD, budget_s: int = BUDGET_S, dispatch=None, command=None) -> dict:
    """One PyRUA-Lean episode on the real arms. Ends on finish(), the cell budget (+ FINISH_ALLOWANCE turns to call
    finish), the per-run cost cap, or the station ending the run (RunAborted)."""
    say = getattr(ex, "console", None) or (lambda line: None)
    show_code = getattr(ex, "on_program", None)
    log_dir = Path(log_dir)
    (log_dir / "cells").mkdir(parents=True, exist_ok=True)
    system = system_prompt(max_cells, budget_s)
    (log_dir / "pyrua_system.md").write_text(system)
    tools = tool_specs()
    messages = [{"role": "user", "content": [{"type": "text", "text": task_card(task)}] + _look_content(ex)}]
    result: dict = {"success": False, "summary": "", "cells": 0, "robot_calls": 0, "finish": None}
    session = CellSession(dispatch or Dispatcher(ex, locate_fn), log_dir, task=task, max_cells=max_cells, say=say,
                          command=command)
    t0, quiet = time.monotonic(), 0
    try:
        for turn in range(1, max_cells + FINISH_ALLOWANCE + 1):
            if status:
                status(f"pyrua: turn {turn}, {result['cells']}/{max_cells} cells")
            content = coder.complete_tools(system, messages, tools, label=f"pyrua:turn{turn}", run_cap_usd=run_cap_usd)
            messages.append({"role": "assistant", "content": content})
            _show_reasoning(ex, turn, content, log_dir, header=f"--- turn {turn}", log_name="pyrua_reasoning.jsonl")
            calls = [b for b in content if getattr(b, "type", None) == "tool_use"]
            if not calls:
                quiet += 1
                if quiet >= 3:
                    result["summary"] = "stopped without calling finish"
                    return result
                messages.append({"role": "user", "content": "Continue with the `python` tool, or call `finish`."})
                continue
            quiet = 0
            results, finished = [], False
            for call in calls:
                args = dict(call.input or {})
                if call.name == "python":
                    result["cells"] += 1
                    code = str(args.get("code", ""))
                    (log_dir / "cells" / f"cell_{result['cells']:03d}.py").write_text(code)
                    if show_code:
                        show_code(result["cells"], code)
                    say(f"=== cell {result['cells']} ({len(code.splitlines())} lines)")
                    for line in code.splitlines()[:60]:
                        say(f"  | {line}")
                gate = getattr(ex, "done_gate", None)
                if call.name == "finish" and args.get("status") == "success" and gate is not None:
                    ok, evidence = gate()               # the run's independent check, before the episode ends
                    result["verified"] = {"ok": ok, "evidence": evidence}
                    if ok is False:
                        msg = (f"finish NOT accepted: {evidence}. The task is not done. Continue with the `python` "
                               "tool from the robot's current state, then call finish again.")
                        say("=== " + msg[:400])
                        with open(log_dir / "pyrua_turns.jsonl", "a") as f:
                            f.write(json.dumps({"turn": turn, "tool": "finish", "input": args,
                                                "rejected": evidence}, default=str) + "\n")
                        results.append({"type": "tool_result", "tool_use_id": call.id, "content": msg,
                                        "is_error": True})
                        continue
                reply = session.tool(call.name, args)
                text, blocks = _reply_blocks(reply)
                r = reply.get("result") or {}
                bits = [f"{k}: {str(r[k]).strip()[:300]}" for k in ("exception", "error", "stdout", "value",
                                                                     "episode_finished") if r.get(k)]
                say(f"  -> {' | '.join(bits) or 'ok'}" + (f" [+{len(blocks) - 1} images]" if len(blocks) > 1 else ""))
                with open(log_dir / "pyrua_turns.jsonl", "a") as f:
                    f.write(json.dumps({"turn": turn, "tool": call.name, "input": args, "result": r,
                                        "images": len(blocks) - 1, "t_s": round(time.monotonic() - t0, 1)},
                                       default=str) + "\n")
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": blocks,
                                "is_error": bool(r.get("error"))})
                if call.name == "finish":
                    finished = True
                    result.update(finish=args, success=args.get("status") == "success",
                                  summary=str(args.get("summary", "")))
            messages.append({"role": "user", "content": results})
            if finished:
                return result
        result["summary"] = result["summary"] or f"turn limit reached ({max_cells} cells + {FINISH_ALLOWANCE})"
        return result
    finally:
        result["robot_calls"] = session.calls
        result["elapsed_s"] = round(time.monotonic() - t0, 1)
        session.close()
