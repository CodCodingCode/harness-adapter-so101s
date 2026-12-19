"""Station bridge: Claude drives the real SO-101 arms through ASPIRE- or CaP-X-style control, any task.

    scripts/start_bridge.sh                # serve runs started from the station page (localhost:8104)
    scripts/start_bridge.sh --llm mock     # a fixed tool script instead of Claude (no cost)

The station page's Policy menu tags a run "[aspire:<model>] <id> <task>" or "[capx:<model>] <id> <task>"; this
bridge answers only those (other planners answer theirs). For each run, dry or live, any task text:
  ASPIRE: Claude acts through robot tools step by step (look / find_color / pixel_to_3d / move_tool / gripper /
          home / done), seeing the live camera images after each motion (live_agent.aspire_agent).
  CaP-X : Claude writes one program against the same robot API (CaP-X prompt style); it runs in the no-network
          sandbox and reaches the robot only through a JSON pipe (live_agent.capx_program).
  PyRUA : Claude writes Python cells in a persistent sandboxed session against PyRUA-Lean's `robo`; images only
          when a cell asks (pyrua_agent.py; tag "[pyrua:<model>...] <id> <task>").
Every motion is checked (5-DoF IK in the real joint ranges, >= 15 mm from the other arm, out of the table, <= 30 deg/s)
and streamed as the station's 20 Hz rows (30 per request; "hold" rows while Claude thinks). The station keeps its
own IK, speed cap, deadman, Esc/Stop and torque-off. Live runs are started only by the person on the page.
Never calls /api/state (the live deadman heartbeat belongs to the person's open page).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .agents import PRICES, Budget, ClaudeCoder, MockCoder
from .live_agent import (SIDES, RealExecutor, RunAborted, aspire_agent, aspire_program_agent, capx_program,
                         capx_prompt)

# "[aspire] <id> <task>", "[aspire:claude-opus-5-5] <id> <task>" or "[aspire:claude-opus-5-5:both] <id> <task>".
# The station's run snapshot does not say which arms a run moves, so the page states it in the tag; without the
# suffix (pages before 2026-12-01 22:10) the run moves the right arm only.
# ...and an optional ASPIRE mode last: "[aspire:claude-sonnet-5-5:both:high:program] <id> <task>" (the page's Mode menu)
TAG_RE = re.compile(r"^\[(aspire|capx|pyrua|gap)(?::([a-z0-9.-]+?))?(?::(both|left|right))?(?::(low|medium|high|xhigh|max))?"
                    r"(?::(steps|program))?\] ")
PG_PREFIX = "#pg"      # task prefix: this run's grasps must come from plan_grasp (RealExecutor.grasp_gate)
EFFORTS = ("low", "medium", "high", "xhigh", "max")    # the station page's Effort menu; no suffix = DEFAULT_EFFORT
DEFAULT_EFFORT = "medium"
# The independent judge (bridge._judge): images only, strict, its own verdict line.
JUDGE_SYSTEM = ("You grade whether a robot finished a task, from camera images alone: the overhead camera before the run "
                "and the cameras after it. You have not seen how the robot worked and you are not its agent; nobody's "
                "claim of success is shown to you. Compare before and after and judge only what the images show. Be "
                "strict: a partial or half-done result is a fail (for a fold, the item must actually be folded over, "
                "not just pushed). If the arms or the camera framing hide what matters, say unsure. Reply with the "
                "first line exactly 'VERDICT: pass', 'VERDICT: fail' or 'VERDICT: unsure', then two or three "
                "sentences on what changed between before and after.")
END_HOLDS = 0          # a finished run stops at the next request once its last motion has run
ROOT = Path(__file__).resolve().parents[2]
RUNNING_STATES = {"starting", "running"}   # monitor.py run states: idle / starting / running / stopping
VIEW_PORT = 8106       # GET http://127.0.0.1:8106/api/program: Claude's current program + its live output (station page)
VIEW_LINES = 2000


@dataclass
class Run:
    key: str
    framework: str
    model: str
    task: str
    live: bool
    ex: RealExecutor
    log_dir: Path
    status: str = "starting"
    finished: bool = False
    result: dict = field(default_factory=dict)
    end_holds: int = 0
    stopped: bool = False
    effort: str = DEFAULT_EFFORT
    aspire_mode: str = "steps"     # the page's Mode menu for this run; without one, the bridge's --aspire-mode


class Bridge:
    def __init__(self, *, llm: str = "claude", model: str = "claude-sonnet-5-5", budget_usd: float = 10.0,
                 max_deg_s: float = 30.0, max_steps: int = 150, out_root: Path | None = None,
                 aspire_mode: str = "steps", pyrua_max_cells: int = 40, pyrua_run_cap_usd: float = 1.0):
        from harness.real.station import FrameGrabber, Station

        from . import gripper

        # the station model with the active gripper profile's jaws on both arms (gripper.py)
        self.station, self.rig = Station(port=8104), gripper.rig_model()      # the shared station tunnel
        self.grabber = FrameGrabber(cams=("overhead", "left_wrist", "right_wrist"))
        self.llm, self.model, self.max_deg_s, self.max_steps = llm, model, max_deg_s, max_steps
        self.pyrua_max_cells, self.pyrua_run_cap_usd = pyrua_max_cells, pyrua_run_cap_usd   # user, 12-04
        self.aspire_mode = aspire_mode    # "program": whole programs + live debugging; "steps": one tool call per move
        self.out_root = out_root or ROOT / "runs" / "real"
        self.budget = Budget(budget_usd, self.out_root / "claude_spend.json")
        self.runs: dict[str, Run] = {}
        self.active: str | None = None
        self.view_lock = threading.Lock()
        self.view: dict = {"run": None, "program": "", "round": 0, "terminal": [], "seq": 0}

    # ------------------------------------------------------------------------------------- program view (page)
    def _view_reset(self, r: "Run") -> None:
        with self.view_lock:
            self.view = {"run": r.key, "program": "", "round": 0, "terminal": [], "seq": self.view["seq"] + 1}

    def _term(self, line: str) -> None:
        with self.view_lock:
            t = self.view["terminal"]
            t.append(f"{time.strftime('%H:%M:%S')}  {line}")
            del t[:-VIEW_LINES]
            self.view["seq"] += 1

    def _show_program(self, rnd: int, code: str) -> None:
        with self.view_lock:
            self.view.update(program=code, round=rnd)
            self.view["seq"] += 1
        self._term(f"=== program {rnd} written ({len(code.splitlines())} lines): running it")

    def view_json(self) -> dict:
        with self.view_lock:
            v = dict(self.view, terminal=list(self.view["terminal"]))
        r = self.runs.get(v["run"]) if v["run"] else None
        if r is not None:
            v.update(task=r.task, framework=r.framework, model=r.model, live=r.live, status=r.status,
                     finished=r.finished, log_dir=str(r.log_dir))
        return v

    def _serve_view(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        bridge = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.split("?")[0] != "/api/program":
                    self.send_error(404)
                    return
                body = json.dumps(bridge.view_json()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")   # the station page (localhost:8104) reads it
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        try:
            srv = ThreadingHTTPServer(("127.0.0.1", VIEW_PORT), H)
        except OSError as exc:
            self.say(f"program view not served on :{VIEW_PORT} ({exc}); is another bridge running?")
            return
        threading.Thread(target=srv.serve_forever, daemon=True, name="program-view").start()

    def say(self, *a) -> None:
        print(time.strftime("%H:%M:%S"), *a, flush=True)

    def _coder(self, model: str, effort: str = DEFAULT_EFFORT):
        return MockCoder() if self.llm == "mock" else ClaudeCoder(self.budget, model=model, effort=effort)

    def _stop(self, why: str) -> None:
        code, _ = self.station.stop_run()
        self.say(f"stopped the run ({code}): {why}")

    # ------------------------------------------------------------------------------------------ one run
    def _start(self, key: str, framework: str, run: dict) -> Run | None:
        m = TAG_RE.match(key)
        model = (m.group(2) if m and m.group(2) else self.model)
        if model not in PRICES:
            self._stop(f"model {model!r} is not allowed (choose from {sorted(PRICES)})")
            return None
        task = key.split(" ", 2)[2] if key.count(" ") >= 2 else key
        # Grasp-source experiment: a task starting "#pg " closes the grippers only at plan_grasp's grasps
        # (RealExecutor.grasp_gate); the prefix is not part of the task Claude, the judge or the review see.
        plan_grasp_only = task.split(" ", 1)[0] == PG_PREFIX
        if plan_grasp_only:
            task = task[len(PG_PREFIX):].lstrip()
        live = (run.get("mode") or "dry") == "live"
        arms = (m.group(3) if m and m.group(3) else "right")
        effort = (m.group(4) if m and m.group(4) else DEFAULT_EFFORT)
        enabled = SIDES if arms == "both" else (arms,)
        try:
            rec = self._recorded_start()
        except RuntimeError as e:
            self._stop(str(e))
            return None
        if rec:   # the station moved the arms to its start pose (recorded / so101_real.SIM_HOME): start there, stay
            start_q = {s: np.radians(rec[s][:5]) for s in SIDES}
            start_deg = {s: rec[s][:5] for s in SIDES}
            start_grip = {s: rec[s][5] / 100.0 for s in SIDES}
        else:     # older station: it moved the arms to SIM_HOME (the station model's home); then START_Q_DEG
            start_q = {s: np.asarray(self.rig.arm[s]["home_q"], float) for s in SIDES}
            start_deg = start_grip = None
        from . import gripper

        # The executor gets its OWN station model: its clearance checks and FK never share state with this thread.
        ex = RealExecutor(gripper.rig_model(), self.grabber, max_deg_s=self.max_deg_s, start_q=start_q, enabled=enabled,
                          start_deg=start_deg, start_grip=start_grip)
        ex.require_plan_grasp = plan_grasp_only
        log_dir = self.out_root / f"{time.strftime('%Y%m%d-%H%M%S')}_{framework}_{'live' if live else 'dry'}"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "run.json").write_text(json.dumps({"task": task, "key": key, "framework": framework,
                                                       "model": model if self.llm != "mock" else "mock",
                                                       "effort": effort,
                                                       "grasp_mode": "plan_grasp_only" if plan_grasp_only else "free",
                                                       "live": live}, indent=1))
        r = Run(key, framework, model, task, live, ex, log_dir, effort=effort,
                aspire_mode=(m.group(5) if m and m.group(5) else self.aspire_mode))
        try:                                               # video of the run (realrun/recorder.py)
            from .recorder import RunRecorder
            r.recorder = RunRecorder(self.grabber, log_dir, say=self.say).start()
        except Exception as e:
            r.recorder = None
            self.say(f"recording could not start: {type(e).__name__}: {e}")
        self.runs[key] = r
        self._view_reset(r)
        ex.console, ex.on_program = self._term, self._show_program
        self._term(f"{framework} {'LIVE' if live else 'dry'} run: {task!r} ({model}, effort {effort})")
        self.active = key
        threading.Thread(target=self._work, args=(r,), daemon=True, name=f"agent-{framework}").start()
        self.say(f"{framework} {'LIVE' if live else 'dry'} run: {task!r} with {'mock' if self.llm == 'mock' else model} "
                 f"(effort {effort}); "
                 f"arms {', '.join(enabled)}; logs {log_dir}")
        return r

    def _recorded_start(self) -> dict | None:
        """Where the station leaves the arms before the first row ({side: 6 units}): its "start" (the recorded pose,
        else so101_real.SIM_HOME, for every run since 2026-12-03); the recorded pose from a station without "start";
        None from an older station (no /api/start_pose). Any other failure stops the run: guessing where the station
        left the arms would make the first rows move them."""
        import urllib.error

        try:
            d = self.station._get("/api/start_pose")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise RuntimeError(f"cannot read the station's start pose (HTTP {e.code}); not starting") from None
        except Exception as e:
            raise RuntimeError(f"cannot read the station's start pose ({e}); not starting") from None
        if d.get("error"):
            raise RuntimeError(f"station start pose: {d['error']}")
        start, rec = d.get("start"), d.get("recorded")
        if start:
            units, label = start["units"], start.get("which", "start pose")
        elif rec:
            units, label = rec["units"], f"recorded start pose ({rec.get('recorded')})"
        else:
            return None
        units = {s: [float(v) for v in units[s]] for s in SIDES}
        self.say(f"station {label}: " + "; ".join(f"{s} {[round(v, 1) for v in units[s]]}" for s in SIDES))
        return units

    def _work(self, r: Run) -> None:
        coder = self._coder(r.model, r.effort)
        verifier = self._verifier(r)                 # the scene before the first motion (tools/verify.py)
        r.ex.done_gate = self._done_gate(r, verifier)  # the same independent check, at every claim of success
        try:
            r.status = f"{r.framework}: camera-out start pose"
            for line in r.ex.safe_start():
                self.say(f"{r.framework}: {line}")
            if r.framework == "pyrua":
                from .pyrua_agent import pyrua_agent
                r.result = pyrua_agent(r.ex, r.task, coder, r.log_dir, max_cells=self.pyrua_max_cells,
                                       run_cap_usd=self.pyrua_run_cap_usd,
                                       status=lambda s: setattr(r, "status", s),
                                       locate_fn=lambda d, h=0.0, c='overhead': self._locate(coder, r.ex, d, h, c))
            elif r.framework == "gap":
                from .gap_agent import gap_agent
                r.result = gap_agent(r.ex, r.task, coder, r.log_dir,
                                     status=lambda s: setattr(r, "status", s),
                                     locate_fn=lambda d, h=0.0, c='overhead': self._locate(coder, r.ex, d, h, c))
            elif r.framework == "aspire" and r.aspire_mode == "program":
                from .live_agent import program_sandbox_mode
                if program_sandbox_mode() == "refuse":
                    # refuse before any Claude call (capx_program would refuse only after the program is written)
                    raise RuntimeError("ASPIRE program mode needs a program sandbox and there is none here: choose "
                                       "Mode: steps on the station page")
                r.result = aspire_program_agent(r.ex, r.task, coder, r.log_dir,
                                                lambda d, h=0.0, c='overhead': self._locate(coder, r.ex, d, h, c),
                                                status=lambda s: setattr(r, "status", s))
            elif r.framework == "aspire":
                r.result = aspire_agent(r.ex, r.task, coder, r.log_dir, max_steps=self.max_steps,
                                        status=lambda s: setattr(r, "status", s),
                                        locate_fn=lambda d, h=0.0, c='overhead': self._locate(coder, r.ex, d, h, c))
            else:
                from .live_agent import program_sandbox_mode
                if program_sandbox_mode() == "refuse":
                    raise RuntimeError("CaP-X runs model-written programs and there is no program sandbox here")
                r.status = "capx: Claude is writing the program"
                content, text = coder.complete("You are a helpful assistant that generates Python code to directly "
                                               "solve the task.", [{"role": "user", "content": capx_prompt(r.task)}],
                                               label="capx:code")
                from .live_agent import _show_reasoning
                _show_reasoning(r.ex, 1, content, r.log_dir, header="--- Claude's thinking for the CaP-X program",
                                with_text=False, log_name="capx_reasoning.jsonl")
                from .agents import _python_block
                code = _python_block(text)
                (r.log_dir / "capx_program.py").write_text(code)
                self._show_program(1, code)
                r.status = "capx: running the program"
                r.result = capx_program(r.ex, code, lambda d, h=0.0, c='overhead': self._locate(coder, r.ex, d, h, c), r.log_dir)
            r.status = f"{r.framework}: finished ({r.result.get('summary') or r.result.get('output', '')[:80]})"
        except RunAborted as exc:
            r.status = f"{r.framework}: aborted ({exc})"
        except Exception as exc:
            r.status = f"{r.framework}: failed: {type(exc).__name__}: {exc}"
            (r.log_dir / "error.txt").write_text(traceback.format_exc())
        finally:
            r.finished = True
            if getattr(r, "recorder", None):
                r.recorder.stop()
            verdict = self._verify(r, verifier)
            cost = getattr(coder, "cost", 0.0)
            (r.log_dir / "result.json").write_text(json.dumps({"status": r.status, "result": r.result,
                                                                "harness_verdict": verdict,
                                                                "cost_usd": round(cost, 4),
                                                                "grasp_gate": r.ex.grasp_gate_log,
                                                                "motions": r.ex.log}, indent=1, default=str))
            self.say(r.status, f"(run cost ${cost:.3f}; total ${self.budget.spent:.2f} of ${self.budget.cap_usd:.2f})")
            self._term(f"=== {r.status} (run cost ${cost:.3f})")
            if verdict:
                self._term(f"=== independent check: {verdict.upper()} (verify.json; the agent claimed "
                           f"{'success' if (r.result or {}).get('success') else 'no success'})")
            try:                                     # a reviewer that did not run it proposes skill fixes (review.py)
                from .review import review_in_background
                review_in_background(r.log_dir, lambda m: None if self.llm == "mock" else
                                     ClaudeCoder(self.budget, model=m, effort="low", max_tokens=6000), self.say)
            except Exception as e:
                self.say(f"failure review could not start: {type(e).__name__}: {e}")

    # -------------------------------------------------------------------------------- independent verdict
    def _frames_now(self) -> dict:
        """The newest frame of every camera straight from the grabber (never waits for queued motion)."""
        import io

        from PIL import Image

        out = {}
        for cam, item in list(self.grabber.latest.items()):
            if item is not None:
                out[cam] = np.asarray(Image.open(io.BytesIO(item[1])).convert("RGB"))
        return out

    def _verifier(self, r: Run):
        try:
            from ..tools.verify import Verifier

            ex = r.ex

            def gaps():
                out = {}
                for s, m in dict(ex.measured).items():
                    if s in ex.enabled and m.get("grip") is not None:
                        t = ex.rig.jaw_gap(s)
                        out[s] = float(np.interp(float(m["grip"]) * 100.0, t[:, 0], t[:, 1]))
                return out

            v = Verifier(frames=self._frames_now, camera=ex._camera, gaps=gaps)
            v.snapshot()
            return v
        except Exception as e:
            self.say(f"independent check off for this run: {type(e).__name__}: {e}")
            return None

    def _verify(self, r: Run, verifier) -> str | None:
        """Grade the finished run from the cameras and grippers, apart from the agent's claim: <run>/verify.json."""
        if verifier is None:
            return None
        try:
            from ..tools.verify import write_report

            from .live_agent import wait_fresh_frames
            wait_fresh_frames(self.grabber, cap_s=0.5)   # frames from after the last motion
            res = r.result or {}
            done = res.get("done")
            claim = {"success": bool(res.get("success")), "summary": res.get("summary") or
                     (done.get("summary") if isinstance(done, dict) else None)}
            extra = []
            if isinstance(res.get("verified"), dict):    # the run's own done() gate, recorded as such
                ev = str(res["verified"].get("evidence", ""))
                extra.append({"name": "done_gate", "kind": "model" if "judge" in ev else "gate",
                              "ok": res["verified"].get("ok"), "evidence": ev})
            report = verifier.verify(r.task, claim, extra)
            if report["verdict"] == "unknown":           # nothing measured could decide (cloth, any free-form task)
                from ..tools.verify import combine
                report["checks"].append(self._judge(r, verifier))
                report["verdict"] = combine(report["checks"])
            after = self._frames_now().get(verifier.view)
            write_report(report, r.log_dir, verifier.before.get(verifier.view), after)
            return report["verdict"]
        except Exception as e:
            (r.log_dir / "verify_error.txt").write_text(traceback.format_exc())
            self.say(f"independent check failed: {type(e).__name__}: {e}")
            return None

    def _done_gate(self, r: Run, verifier):
        """The callable every harness runs when its agent claims success (live_agent.check_done, PyRUA's finish):
        the run's own independent check (measured, else the judge), now. (False, why) sends the agent back to work.
        "Cannot tell" (arms in the view, usually) is sent back once to clear the view; after that it is accepted."""
        seen_unknown = [0]

        def gate():
            ok, evidence = self._check_now(r, verifier)
            if ok is None and seen_unknown[0] == 0:
                seen_unknown[0] += 1
                return False, (f"{evidence}. The check could not tell from the cameras: move the arms out of the "
                               "overhead camera's view (and away from what the task changed), then finish again")
            return ok, evidence
        return gate

    def _check_now(self, r: Run, verifier) -> tuple[bool | None, str]:
        """verify.json's check, mid-run: measured checks, else the model judge (images only, never the claim)."""
        if verifier is None:
            return None, "independent check unavailable (no camera at the start of the run)"
        from ..tools.verify import combine

        r.ex.drain()
        time.sleep(0.5)                              # a frame from after the last motion
        rep = verifier.verify(r.task, None, [])
        if rep["verdict"] == "unknown":
            rep["checks"].append(self._judge(r, verifier))
            rep["verdict"] = combine(rep["checks"])
        decisive = [c for c in rep["checks"] if c.get("ok") is not None] or rep["checks"]
        why = "; ".join(f"{c['name']}: {c.get('evidence', '')}" for c in decisive)[:900]
        with open(r.log_dir / "done_checks.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "verdict": rep["verdict"], "checks": rep["checks"]}, default=str) + "\n")
        self._term(f"=== independent check of the claim: {rep['verdict'].upper()} ({why[:200]})")
        return {"pass": True, "fail": False}.get(rep["verdict"]), f"independent check {rep['verdict']}: {why}"

    def _judge(self, r: Run, verifier) -> dict:
        """An independent model judge for a run no measured check could grade: a separate Claude call that sees only
        the task and the overhead image from before the run and the cameras now; never the agent's conversation or
        its claim. A fixed model (SO101_JUDGE_MODEL, default Opus 5.5) so verdicts compare across runs and models."""
        name = "model_judge"
        if self.llm == "mock":
            return {"name": name, "kind": "model", "ok": None, "evidence": "no judge with the mock planner"}
        from .live_agent import _jpeg_block

        before = verifier.before.get(verifier.view)
        now = self._frames_now()
        if before is None or now.get(verifier.view) is None:
            return {"name": name, "kind": "model", "ok": None, "evidence": "no overhead image before/after"}
        content = [{"type": "text", "text": f"Task given to the robot: {r.task}\n\nOverhead camera BEFORE the run:"},
                   _jpeg_block(np.asarray(before)),
                   {"type": "text", "text": "Overhead camera AFTER the run (now):"}, _jpeg_block(np.asarray(now[verifier.view]))]
        for cam in ("left_wrist", "right_wrist"):
            if now.get(cam) is not None:
                content += [{"type": "text", "text": f"{cam} camera now (half size):"},
                            _jpeg_block(np.ascontiguousarray(np.asarray(now[cam])[::2, ::2]))]
        model = os.environ.get("SO101_JUDGE_MODEL", "claude-opus-5-5")
        try:
            _, text = ClaudeCoder(self.budget, model=model, effort="medium", max_tokens=4000).complete(
                JUDGE_SYSTEM, [{"role": "user", "content": content}], label="verify:judge")
        except Exception as e:
            return {"name": name, "kind": "model", "ok": None, "evidence": f"judge could not run ({type(e).__name__}: {e})"}
        m = re.search(r"VERDICT:\s*(pass|fail|unsure)", text or "", re.I)
        why = (text or "").strip().replace("\n", " ")[:600]
        ok = None if not m or m.group(1).lower() == "unsure" else m.group(1).lower() == "pass"
        return {"name": name, "kind": "model", "ok": ok, "evidence": f"{model}: {why}", "model": model}

    def _locate(self, coder, ex: RealExecutor, description: str, height_m: float = 0.0,
                camera: str = "overhead") -> list[float]:
        """locate(): Claude points at the object in a camera image; the pixel is projected to 3D."""
        from .live_agent import _jpeg_block

        rgb = ex.frames().get(camera)
        if rgb is None:
            raise ValueError(f"no {camera} frame")
        content, text = coder.complete(
            "You locate objects in a 640x480 robot camera image. Reply with only JSON: {\"u\": <pixel x>, \"v\": "
            "<pixel y>} at the centre of the object, or {\"visible\": false}.",
            [{"role": "user", "content": [_jpeg_block(rgb), {"type": "text", "text": f"Where is: {description}?"}]}],
            label="capx:locate pixel")
        m = re.search(r"\{.*\}", text, re.S)
        found = json.loads(m.group(0)) if m else {}
        if "u" not in found:
            raise ValueError(f"{description!r} is not visible in the {camera} camera")
        return ex.pixel_to_3d(camera, float(found["u"]), float(found["v"]), height_m)

    @staticmethod
    def _per_key(rows: list[dict]) -> dict:
        """Station answer from precomputed pose rows (no kinematics on this thread)."""
        pk = {}
        for s in SIDES:
            pk[f"action.{s}_eef_xyz"] = [row[s][0] for row in rows]
            pk[f"action.{s}_eef_rot6"] = [row[s][1] for row in rows]
            pk[f"action.{s}_grip"] = [min(max(row[s][2], 0.0), 1.0) for row in rows]
        return pk

    def handle(self, req: dict, run: dict, framework: str, key: str) -> None:
        if key in self.runs:
            r = self.runs[key]
        else:
            r = self.runs[key] = self._start(key, framework, run)    # None if refused: not retried
        if r is None:
            return
        if r.stopped:
            return
        if r.finished and not r.ex.queue and r.ex._inflight == 0:
            r.end_holds += 1
            if r.end_holds > END_HOLDS:
                r.stopped = True
                self._stop(r.status)
                return
        t0 = time.perf_counter()
        rows = r.ex.on_request(req.get("state"))
        label = f"{framework}:{'mock' if self.llm == 'mock' else r.model}{' LIVE' if r.live else ''} | {r.status}"
        code, body = self.station.answer(int(req["id"]), self._per_key(rows), label[:120])
        with open(r.log_dir / "answers.jsonl", "a") as f:
            f.write(json.dumps({"id": int(req["id"]), "ms": round((time.perf_counter() - t0) * 1000, 1),
                                "hold": not bool(r.ex.queue) and r.ex._inflight == 0, "http": code}) + "\n")
        if code == 200:
            r.ex.accepted()
        else:
            self.say(f"answer {req['id']} -> {code} {body}")
            msg = body.get("msg", "") if isinstance(body, dict) else str(body)
            if code == 409 and "no such request" not in msg:
                # The station refused these rows: drop them and send hold rows it takes, so the run goes on (before,
                # the same rows went back until the station's 20 s timeout ended the run).
                r.ex.reject(msg)
                self._term(f"=== the station refused that motion ({msg}): dropped, the arm holds where it was")

    def serve_forever(self, until: float | None = None) -> None:
        last = 0
        self._serve_view()
        self.say(f"bridge up: [aspire]/[capx]/[pyrua] runs, dry or live, any task; Claude {'mock' if self.llm == 'mock' else self.model} "
                 f"by default; budget ${self.budget.cap_usd:.2f} (spent ${self.budget.spent:.2f})")
        while until is None or time.monotonic() < until:
            try:
                resp = self.station.poll(after=last, wait=1.5)
            except OSError as exc:
                self.say(f"station unreachable ({exc}); is the 8104 tunnel up?")
                time.sleep(2.0)
                continue
            req, run = resp.get("request"), resp.get("run") or {}
            task, state = run.get("task") or "", run.get("state")
            if self.active and (task != self.active or state not in RUNNING_STATES):
                active = self.runs.get(self.active)
                if active is not None and not active.finished:
                    active.ex.abort(f"station run ended ({state})")
                self.active = None
            if req:
                last = max(last, int(req["id"]))
            tag = TAG_RE.match(task)
            if req and tag:
                try:
                    self.handle(req, run, tag.group(1), task)
                except Exception:
                    self.say("error while answering:\n" + traceback.format_exc())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--llm", choices=("claude", "mock"), default="claude")
    ap.add_argument("--model", default="claude-sonnet-5-5", help="default when the page does not name one")
    ap.add_argument("--budget-usd", type=float, default=10.0, help="hard cap on total Claude spend (ledger in runs/)")
    ap.add_argument("--max-deg-s", type=float, default=30.0)
    ap.add_argument("--max-steps", type=int, default=150, help="ASPIRE steps mode: tool calls per run")
    ap.add_argument("--aspire-mode", choices=("program", "steps"), default="steps",
                    help="program: Claude writes whole programs, debugged live; steps: one tool call per move")
    ap.add_argument("--pyrua-max-cells", type=int, default=40, help="PyRUA: python cells per run")
    ap.add_argument("--pyrua-run-cap-usd", type=float, default=1.0, help="PyRUA: Claude spend cap per run")
    a = ap.parse_args(argv)
    if a.llm == "claude" and not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        print("note: no ANTHROPIC_API_KEY in this shell; Claude calls will fail.")
    Bridge(llm=a.llm, model=a.model, budget_usd=a.budget_usd, max_deg_s=a.max_deg_s,
           max_steps=a.max_steps, aspire_mode=a.aspire_mode, pyrua_max_cells=a.pyrua_max_cells,
           pyrua_run_cap_usd=a.pyrua_run_cap_usd).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
