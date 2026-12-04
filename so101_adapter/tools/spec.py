"""A harness-neutral description of a tool, and converters to the formats harnesses use.

A ``ToolSpec`` is a plain callable plus a JSON-Schema of its arguments and a description written for the
model that will call it. Nothing here knows about ASPIRE, CaP-X or any other harness: a port wraps these
specs in whatever the harness expects (a provider, an ApiBase method, an LLM tool, a gRPC endpoint).

    specs = toolkit.specs()
    anthropic_tools = [s.anthropic() for s in specs]       # Messages API tool definitions
    openai_tools    = [s.openai() for s in specs]          # function-calling definitions
    api_doc         = python_api_doc(specs)                # signature + docstring text for code-writing prompts
    result          = call(specs, "move_tool", {...})      # dispatch a model's tool call
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict                       # JSON Schema (type: object)
    fn: Callable = field(repr=False, compare=False)
    group: str = "robot"                   # robot | perception | grasping | kinematics | info

    def __call__(self, **kwargs):
        return self.fn(**kwargs)

    def anthropic(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}

    def openai(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def signature(self) -> str:
        props, required = self.parameters.get("properties", {}), set(self.parameters.get("required", ()))
        args = []
        for name, schema in props.items():
            if name in required:
                args.append(name)
            else:
                args.append(f"{name}={schema.get('default', None)!r}")
        return f"{self.name}({', '.join(args)})"


def obj(properties: dict | None = None, required: Sequence[str] = ()) -> dict:
    """A JSON-Schema object with no extra keys."""
    return {"type": "object", "properties": dict(properties or {}), "required": list(required),
            "additionalProperties": False}


def python_api_doc(specs: Sequence[ToolSpec]) -> str:
    """Signature + description per tool, for prompts where the model writes code against these functions."""
    return "\n\n".join(f"{s.signature()}\n    " + s.description.replace("\n", "\n    ") for s in specs)


def call(specs: Sequence[ToolSpec], name: str, arguments: dict | str | None):
    """Dispatch one tool call (arguments as a dict or JSON text). Unknown names raise KeyError."""
    by_name = {s.name: s for s in specs}
    if name not in by_name:
        raise KeyError(f"unknown tool {name!r}; available: {sorted(by_name)}")
    args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
    return by_name[name].fn(**args)


def namespace(specs: Sequence[ToolSpec]) -> dict[str, Callable]:
    """name -> function, for exec()-style harnesses that inject tools as globals."""
    return {s.name: s.fn for s in specs}


def describe(fn: Callable) -> str:
    return inspect.cleandoc(fn.__doc__ or "")
