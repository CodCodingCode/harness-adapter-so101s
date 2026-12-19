"""Claude (or a free mock) as the model behind the bridge's ASPIRE / CaP-X runs, plus the spend ledger.

Spending: every response's usage is priced and added to a ledger with a hard cap (default $10, the budget the
user approved for the first runs); a request that could cross it is refused.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path


# $ per million tokens: input, output, cache read, cache write (5 min). claude-api skill table, 2026-11.
PRICES = {"claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5), "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
          "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125)}
SERVER_FALLBACK = {"claude-sonnet-5-5", "claude-opus-5-5"}   # Haiku 5.5 has no server-side refusal fallback
EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "real"


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, cap_usd: float, ledger: Path):
        self.cap_usd, self.ledger = float(cap_usd), Path(ledger)
        self.state = json.loads(self.ledger.read_text()) if self.ledger.exists() else {"spent_usd": 0.0, "calls": []}

    @property
    def spent(self) -> float:
        return float(self.state["spent_usd"])

    def ensure(self, reserve_usd: float = 0.25) -> None:
        if self.spent + reserve_usd > self.cap_usd:
            raise BudgetExceeded(f"Claude budget: ${self.spent:.2f} of ${self.cap_usd:.2f} spent; refusing another call")

    def charge(self, model: str, usage, label: str, secs: float | None = None) -> float:
        p_in, p_out, p_read, p_write = PRICES[model]
        cost = (usage.input_tokens * p_in + usage.output_tokens * p_out
                + (usage.cache_read_input_tokens or 0) * p_read
                + (usage.cache_creation_input_tokens or 0) * p_write) / 1e6
        self.state["spent_usd"] = round(self.spent + cost, 6)
        self.state["calls"].append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": label, "model": model,
                                    "input": usage.input_tokens, "output": usage.output_tokens,
                                    "cache_read": usage.cache_read_input_tokens or 0,
                                    "cache_write": usage.cache_creation_input_tokens or 0, "usd": round(cost, 6),
                                    **({"secs": round(secs, 1)} if secs is not None else {})})
        if secs is not None and secs > SLOW_CALL_S:
            print(f"slow Claude call: {label} took {secs:.0f} s (API overloaded or retrying)", flush=True)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.ledger.write_text(json.dumps(self.state, indent=1))
        return cost


CALL_TIMEOUT_S = 60.0   # per attempt
SLOW_CALL_S = 20.0


class ClaudeCoder:
    """One Claude conversation per planning job. Credentials come from the environment (ANTHROPIC_API_KEY or an
    `ant auth login` profile); this class never reads or stores a key itself."""

    def __init__(self, budget: Budget, model: str = "claude-sonnet-5-5", effort: str = "medium",
                 max_tokens: int = 16000):
        import anthropic

        if model not in PRICES:
            raise ValueError(f"no price for {model!r}: add it to PRICES before spending on it")
        # SDK defaults wait up to 10 min per attempt and retry overload/rate limits silently: a stalled call then
        # looks like a frozen arm (2026-12-03: program1 took 116 s). Cap each attempt; slow calls are printed.
        self.client = anthropic.Anthropic(timeout=CALL_TIMEOUT_S, max_retries=2)
        self.budget, self.model, self.effort, self.max_tokens = budget, model, effort, max_tokens
        self.cost = 0.0

    def complete(self, system: str, messages: list, label: str):
        self.budget.ensure()
        effort = "low" if label.startswith("capx:locate") else self.effort   # the run's effort (station page)
        extra = {}
        if self.model in SERVER_FALLBACK:   # a policy decline is re-run on a fallback model inside the same call
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        t0 = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.model, max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": effort},   # live programs: low, so a debug round takes seconds, not ~30 s
            **extra,
        )
        self.cost += self.budget.charge(self.model, response.usage, label, time.perf_counter() - t0)
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined: {getattr(response.stop_details, 'category', None)}")
        text = "".join(b.text for b in response.content if b.type == "text")
        return response.content, text

    def complete_tools(self, system: str, messages: list, tools: list, label: str, run_cap_usd: float = 3.0):
        """One agent turn with client tools. Returns the response content (append it unchanged)."""
        self.budget.ensure()
        if self.cost >= run_cap_usd:
            raise BudgetExceeded(f"this run reached its ${run_cap_usd:.2f} cap")
        extra = {}
        if self.model in SERVER_FALLBACK:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        t0 = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=messages,
            # strict by default; a tool may opt out with "strict": False (move_sequence: its step shapes compiled to a
            # grammar the API refused as too large, 12-04 15:59; run_sequence validates every step itself)
            tools=[{"strict": True, **t} for t in tools],
            thinking={"type": "adaptive", "display": "summarized"},
            # the run's effort, chosen on the station page (default medium: at low the live agent settled for one
            # attempt and "wrapped up", 12-03 19:3x; medium is the starting point for multistep tool use)
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},   # the conversation grows every turn: cache its prefix
            **extra,
        )
        self.cost += self.budget.charge(self.model, response.usage, label, time.perf_counter() - t0)
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined: {getattr(response.stop_details, 'category', None)}")
        return response.content


class MockCoder:
    """No LLM: answers with a fixed program / tool script (tests the whole pipeline for free)."""

    model, cost = "mock", 0.0

    def complete(self, system: str, messages: list, label: str):
        if "pixel" in system.lower() and "locate" in label:          # vision locate(): a fixed pixel
            return [{"type": "text", "text": '{"u": 320, "v": 240}'}], '{"u": 320, "v": 240}'
        if label == "capx:code" or label.startswith("aspire:program"):   # live robot API program
            text = (EXAMPLES / "capx_live_mock.py").read_text()
            return [{"type": "text", "text": text}], text
        return [{"type": "text", "text": ""}], ""

    # a fixed tool script for the live agent (tests the whole real-time loop for free)
    SCRIPT = [("look", {}), ("gripper", {"arm": "right", "opening": 1.0}),
              ("move_tool", {"arm": "right", "x": 0.11, "y": -0.05, "z": 0.10, "pitch_deg": 90, "yaw_deg": None}),
              ("move_tool", {"arm": "right", "x": 0.11, "y": -0.05, "z": 0.06, "pitch_deg": 90, "yaw_deg": None}),
              ("gripper", {"arm": "right", "opening": 0.3}), ("home", {"arm": "right"}),
              ("done", {"summary": "mock script finished"})]

    # PyRUA (cells): the same small motion as SCRIPT, written as two cells
    PYRUA_SCRIPT = [
        ("python", {"code": "s = robo.state()\nprint(s.right.enabled, s.right.commanded_xyz)\n"
                            "robo.set_gripper('right', robo.OPEN)\n"
                            "m = robo.move_to('right', (0.11, -0.05, 0.10))\nprint(m.ok, m.message)\n"
                            "robo.show('overhead')"}),
        ("python", {"code": "m = robo.move_to('right', (0.11, -0.05, 0.06))\nprint(m.ok, m.reached)\n"
                            "g = robo.set_gripper('right', 0.3)\nprint(g.ok)\nrobo.home('right')"}),
        ("finish", {"status": "success", "summary": "mock script finished"}),
    ]

    def complete_tools(self, system: str, messages: list, tools: list, label: str, run_cap_usd: float = 3.0):
        from types import SimpleNamespace

        step = sum(1 for m in messages if m["role"] == "assistant")
        script = self.PYRUA_SCRIPT if any(t["name"] == "python" for t in tools) else self.SCRIPT
        name, args = script[min(step, len(script) - 1)]
        return [SimpleNamespace(type="tool_use", name=name, input=args, id=f"mock{step}")]


def _python_block(text: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()
