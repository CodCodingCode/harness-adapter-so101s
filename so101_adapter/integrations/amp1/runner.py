"""One AMP1 episode on an SO-101 adapter, with one free-text instruction, using AMP's own processes unchanged.

    robot server  python -m amp.robot_server --config server.json      (perception, IK, previews, executor)
    gateway       python -m amp.gateway --config gateway.json          (route whitelist, ledger, episode ends)
    link client   a thread here: amp.robots.jobs.serve over the adapter (one job: the instruction)
    agent         amp.agents.run.run() here, with the amp1_so101 harness root; its kernel is AMP's (bwrap on Linux)

The flow is AMP's: the link client hellos (embodiment + robot description) and sends a one-task catalog; the
gateway claims that task, which queues a job; the link client runs it (begin_episode, then one observe/apply per
control step); once the gateway sees the episode ready the agent starts, and the episode ends when the agent
finishes, the step budget runs out or a limit hits.

Spend: AMP's own per-episode cap (``max_cost_usd``) stops the agent; every model turn's cost is also written to
the caller's ledger (``ledger``: a JSON {"spent_usd", "calls"} like realrun.agents.Budget), and a turn is refused
before it starts once the ledger's total cap would be passed.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import ensure_amp
from . import harness as H

ensure_amp()

from amp.agents.llm.base import BudgetExhausted, Turn  # noqa: E402

AGENT = "so101"
TASK_SET_LABEL = "AMP1 on SO-101"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_http(url: str, timeout_s: float, proc: subprocess.Popen) -> None:
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{url}: the process exited with {proc.returncode} (see its log)")
        try:
            urllib.request.urlopen(url, timeout=1.0).read()
            return
        except urllib.error.HTTPError:
            return                                         # it answers: up
        except Exception:
            time.sleep(0.2)
    raise TimeoutError(f"{url} did not come up in {timeout_s:.0f} s")


# ------------------------------------------------------------------------------------------------ spend ledger
class Ledger:
    """The caller's spend file: {"spent_usd", "calls": [...]}, with a total cap."""

    def __init__(self, path: str | Path, cap_usd: float):
        self.path, self.cap_usd = Path(path), float(cap_usd)
        self.lock = threading.Lock()

    def _state(self) -> dict:
        return json.loads(self.path.read_text()) if self.path.exists() else {"spent_usd": 0.0, "calls": []}

    @property
    def spent(self) -> float:
        return float(self._state()["spent_usd"])

    def ensure(self, reserve_usd: float = 0.05) -> None:
        if self.spent + reserve_usd > self.cap_usd:
            raise BudgetExhausted(f"ledger {self.path}: ${self.spent:.2f} of ${self.cap_usd:.2f} spent")

    def charge(self, model: str, turn: Turn, label: str) -> None:
        with self.lock:
            st = self._state()
            usd = float(turn.billed_cost_usd if turn.billed_cost_usd is not None else turn.cost_usd or 0.0)
            u = turn.usage or {}
            st["spent_usd"] = round(float(st["spent_usd"]) + usd, 6)
            st["calls"].append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": label, "model": model,
                                "input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0),
                                "cache_read": u.get("cache_read_input_tokens", 0),
                                "cache_write": u.get("cache_creation_input_tokens", 0), "usd": round(usd, 6),
                                "secs": round(turn.latency_s, 1)})
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(st, indent=1))


class LedgerLLM:
    """Wraps AMP's LLM client: checks the ledger before each turn and charges it after."""

    def __init__(self, inner, ledger: Ledger, model: str, label: str):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_ledger", ledger)
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_label", label)

    def create(self, **kw) -> Turn:
        self._ledger.ensure()
        turn = self._inner.create(**kw)
        self._ledger.charge(self._model, turn, self._label)
        return turn

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


# ------------------------------------------------------------------------------------------------ the link side
class _Worker:
    """amp.robots.jobs Worker over a SimAdapter: reset the one task, then AMP's run_episode."""

    def __init__(self, link, adapter, *, max_steps: int | None, log):
        self.link, self.adapter, self.max_steps, self.log = link, adapter, max_steps, log
        self.loaded: str | None = None
        self.results: list[dict] = []
        self.stop = threading.Event()

    def stop_reason(self) -> str | None:
        return "the run is over" if self.stop.is_set() else None

    def run_job(self, job: dict, task: str, k: int, run: str = "") -> dict:
        from amp.robots.capgym.client import run_episode

        if self.loaded != task:
            self.adapter.load(task)
            self.loaded = task
        self.adapter.reset(k)
        res = run_episode(self.link, self.adapter, task=task, instruction=self.adapter.instruction(),
                          episode=k, max_steps=self.max_steps, job_id=job.get("job_id"), log=self.log)
        self.results.append(res)
        # AMP keys result records by env_name / task_name (amp.robot_server.results.record_key)
        return {"env_name": task, "task_name": task, "episode": k, **res}

    def unload(self) -> None:
        with contextlib.suppress(Exception):
            self.adapter.close()
        # the twin rendered on this (the link) thread: release its GL context here too, or freeing it from another
        # thread can hang (macOS CGL)
        release = getattr(self.adapter, "release", None)
        if callable(release):
            with contextlib.suppress(Exception):
                release()
        self.loaded = None


@dataclass
class EpisodeResult:
    out_dir: Path
    ep_dir: Path | None = None
    ledger_row: dict | None = None
    link: list[dict] = field(default_factory=list)
    agent_exit: int | None = None
    error: str = ""

    def summary(self) -> dict:
        row = self.ledger_row or {}
        return {"out_dir": str(self.out_dir), "ep_dir": str(self.ep_dir) if self.ep_dir else None,
                "end": row.get("end") or row.get("reason"), "success": row.get("success"),
                "steps": (self.link[0].get("steps") if self.link else None), "agent_exit": self.agent_exit,
                "error": self.error}


# ------------------------------------------------------------------------------------------------ one episode
def run(adapter, *, out_dir: str | Path, model: str = "opus-5.5", reasoning: str | None = "high",
        max_steps: int | None = 3000, max_turns: int = 120, wall_s: float = 1800.0, max_cost_usd: float = 3.0,
        idle_timeout_s: float = 600.0, sandbox: str = "auto", ledger: Ledger | None = None, llm=None,
        log=print) -> EpisodeResult:
    """Run one episode of ``adapter``'s instruction. ``llm``: an object with AMP's ``create(...) -> Turn`` (a mock;
    no model is called), else AMP builds the model's client from ``model`` / ``reasoning`` and the environment's
    key. ``sandbox``: "auto" (AMP's bwrap; Linux) or "none" (no isolation: mock tests only)."""
    from amp.agents import run as agent_run
    from amp.agents import models
    from amp.contracts.eval import AgentRunConfig, EvalProtocol
    from amp.contracts.gateway import GatewayConfig
    from amp.contracts.server import ServerConfig
    from amp.eval.gateway_client import GatewayClient
    from amp.kernel import Kernel
    from amp.link.client import LinkClient
    from amp.robots import jobs
    from amp.robots.capgym.client import wire_idle

    if sandbox not in ("auto", "none"):
        raise ValueError("sandbox: 'auto' or 'none'")
    if sandbox == "auto" and not sys.platform.startswith("linux"):
        raise RuntimeError("AMP's kernel sandbox is bwrap (Linux only); use sandbox='none' only for mock tests")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = EpisodeResult(out)
    root = H.build_root(out / "harnesses")
    reg = H.registry(root)
    spec = reg.load(H.NAME)
    srv_port, gw_port = free_port(), free_port()
    srv_url, gw_url = f"http://127.0.0.1:{srv_port}", f"http://127.0.0.1:{gw_port}"
    for d in ("server_state", "results", "gateway_state", "episodes"):
        (out / d).mkdir(exist_ok=True)
    s = spec.server
    srv_cfg = ServerConfig(port=srv_port, state_dir=str(out / "server_state"), harness=H.NAME,
                           results_dir=str(out / "results"), cameras=s.cameras, info_mode=s.info_mode,
                           obstacles=s.obstacles, extra=dict(s.env), embodiments=("*",),
                           idle_timeout_s=idle_timeout_s, episode_timeout_s=wall_s + 300)
    (out / "server.json").write_text(srv_cfg.to_json())
    key = secrets.token_hex(16)
    key_file = out / "gateway_state" / "operator.key"
    key_file.write_text(key)
    os.chmod(key_file, 0o600)
    gw_cfg = GatewayConfig(port=gw_port, state_dir=str(out / "gateway_state"), key_file=str(key_file),
                           slots={"slot0": srv_url}, harness_dir=str(root))
    (out / "gateway.json").write_text(gw_cfg.to_json())
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ensure_amp()), os.environ.get("PYTHONPATH", "")])}
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        env.pop(k, None)                                   # only the agent (this process) talks to a model
    procs: list[subprocess.Popen] = []
    link_thread = None
    link = None
    try:
        with open(out / "robot_server.log", "w") as lf:
            procs.append(subprocess.Popen([sys.executable, "-m", "amp.robot_server", "--config",
                                           str(out / "server.json")], env=env, stdout=lf, stderr=subprocess.STDOUT))
        with open(out / "gateway.log", "w") as lf:
            procs.append(subprocess.Popen([sys.executable, "-m", "amp.gateway", "--config", str(out / "gateway.json"),
                                           "--idle-timeout-s", str(idle_timeout_s),
                                           "--episode-timeout-s", str(wall_s + 300)],
                                          env=env, stdout=lf, stderr=subprocess.STDOUT))
        _wait_http(f"{srv_url}/api/state", 60, procs[0])
        _wait_http(f"{gw_url}/harness/slots", 60, procs[1])

        # the link client: hello, catalog, then jobs until told to quit
        emb = adapter.embodiment()
        link = LinkClient(srv_url, client="so101", embodiment=emb, robot=adapter.robot_description())
        wire_idle(link, adapter)
        link.hello()
        catalog = jobs.Catalog(policy_label=TASK_SET_LABEL, output_dir=str(out / "results"), episodes_per_task=1,
                               tasks=adapter.tasks())
        worker = _Worker(link, adapter, max_steps=max_steps, log=lambda m, **_: log(f"[link] {m}"))

        def serve():
            try:
                jobs.serve(link, catalog, worker, log=lambda m: log(f"[link] {m}"))
            except Exception as exc:   # noqa: BLE001
                log(f"[link] stopped: {type(exc).__name__}: {exc}")

        link_thread = threading.Thread(target=serve, name="so101-link", daemon=True)
        link_thread.start()

        # claim the task through the gateway, then wait until the episode is ready
        gw = GatewayClient(gw_url, lambda: key)
        task = adapter.tasks()[0]["name"]
        claim = None
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            code, body = gw.claim(agent=AGENT, harness=H.NAME, task=task, episode=0)
            if code == 200 and body.get("token"):
                claim = body
                break
            time.sleep(1.0)
        if claim is None:
            raise RuntimeError(f"gateway claim failed: {code} {body}")
        eid = claim["episode_id"]
        ep_dir = out / "episodes" / eid
        ep_dir.mkdir(parents=True)
        result.ep_dir = ep_dir
        (ep_dir / "episode.json").write_text(json.dumps({"gateway": gw_url, "token": claim["token"],
                                                         "base": claim["base"], "episode_id": eid,
                                                         "instruction": claim.get("instruction") or ""}))
        os.chmod(ep_dir / "episode.json", 0o600)
        prof = models.profile(model, reasoning, max_turns=max_turns, wall_s=wall_s, max_cost_usd=max_cost_usd)
        AgentRunConfig(agent=prof, harness=H.NAME, kernel_python=sys.executable,
                       protocol=EvalProtocol(idle_timeout_s=idle_timeout_s, episode_timeout_s=wall_s + 300)
                       ).write(ep_dir)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            code, st = gw.episode(eid)
            if code == 200 and (st.get("over") or (st.get("live") or {}).get("state") == "ready"):
                break
            time.sleep(0.5)
        log(f"[amp1] episode {eid} ready; agent {model} ({reasoning}), sandbox {sandbox}")

        # the agent, in this process (its kernel is a child process)
        if llm is not None or ledger is not None:
            real_build = agent_run.build_llm

            def build_llm(prof, runtime, *, environ=None):
                inner = llm if llm is not None else real_build(prof, runtime, environ=environ)
                return inner if ledger is None else LedgerLLM(inner, ledger, prof.model.key, f"amp1:{eid}")

            agent_run.build_llm = build_llm
        kernel_cls = None
        if sandbox == "none":
            def kernel_cls(*args, **kw):                   # run() passes sandbox= itself: override it
                kw["sandbox"] = "none"
                return Kernel(*args, **kw)
        old_trace = {k: os.environ.get(k) for k in ("AMP_TRACE_DIR", "AMP_TRACE")}
        os.environ["AMP_TRACE_DIR"] = str(ep_dir / "trace")
        os.environ["AMP_TRACE"] = f"{eid}/agent"
        try:
            result.agent_exit = agent_run.run(ep_dir, registry=reg, kernel_cls=kernel_cls)
        finally:
            if llm is not None or ledger is not None:
                agent_run.build_llm = real_build
            for k, v in old_trace.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            code, st = gw.episode(eid)
            if code == 200 and st.get("over"):
                result.ledger_row = st.get("row")
                break
            time.sleep(1.0)
        result.link = list(worker.results)
        worker.stop.set()
    except Exception as exc:   # noqa: BLE001
        result.error = f"{type(exc).__name__}: {exc}"
        log(f"[amp1] {result.error}")
    finally:
        for p in procs:
            with contextlib.suppress(Exception):
                p.terminate()
        for p in procs:
            with contextlib.suppress(Exception):
                p.wait(timeout=10)
        if link_thread is not None:
            link_thread.join(timeout=5)
        (out / "result.json").write_text(json.dumps(result.summary(), indent=1, default=str))
    return result
