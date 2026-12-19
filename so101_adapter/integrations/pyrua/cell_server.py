"""The sandboxed PyRUA-Lean cell process: one persistent `python` session for one run.

Started by the bridge (realrun/pyrua_agent.py) inside the OS sandbox (macOS sandbox-exec, or bubblewrap with no
network under WSL/Linux), as ``python -I cell_server.py <pyrualean_src> <workspace>``. It holds PyRUA-Lean's own
``ArmToolkit`` (arm "cells", the same code the paper ran) around an ``So101Robot`` whose primitives go back to the
bridge over this process's stdio.

Protocol, one JSON object per line:
  bridge -> here : {"op": "init", "task", "max_cells", "images", "feedback"}  then
                   {"op": "tool", "name": "python"|"finish", "input": {...}}   (one at a time)
  here -> bridge : {"call": <primitive>, "kwargs": {...}}   while a cell runs; the bridge answers each with
                   {"result": ...} | {"error": "..."} | {"aborted": true}
                   {"reply": {"result": {...}, "images": [<base64>, ...]}}   when the tool call is finished
Anything a cell prints goes to the tool result (ArmToolkit captures it), never to this pipe.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    src, workspace = argv[1], Path(argv[2])
    here = str(Path(__file__).resolve().parent)
    for p in (src, here):
        if p not in sys.path:
            sys.path.insert(0, p)
    pipe_out, pipe_in = sys.stdout, sys.stdin
    sys.stdout = sys.stderr                      # stray prints (imports, warnings) must not corrupt the pipe

    from pyrualean.arms import ArmToolkit
    from so101_pyrua_robot import PipeBackend, So101Robot

    init = json.loads(pipe_in.readline())
    robo = So101Robot(PipeBackend(pipe_out, pipe_in), task=init.get("task", ""))
    kit = ArmToolkit(robo, arm="cells", workspace=workspace, images=init.get("images", "on-demand"),
                     feedback=init.get("feedback", "rich"), max_turns=init.get("max_cells"))
    for line in pipe_in:
        req = json.loads(line)
        if req.get("op") == "quit":
            break
        res = kit.execute_tool(req["name"], req.get("input") or {})
        reply = {"result": res.result, "images": [base64.b64encode(b).decode() for b in res.images],
                 "turn": kit.turns[-1] if kit.turns else None}
        pipe_out.write(json.dumps({"reply": reply}, default=str) + "\n")
        pipe_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
