#!/usr/bin/env bash
# Start the station bridge (ASPIRE / CaP-X with Claude) and the perception servers its tools call.
# Machine-specific settings live in .env here (gitignored), never in this repo:
#   SO101_LAPTOP=<ssh host>         set: run the whole stack on that Windows+WSL robot laptop (scripts/laptop_start.py)
#                                   and tunnel the station page (8104/8105) and program panel (8106) to localhost here.
#                                   unset: run the bridge and perception on this machine.
#   SO101_LAPTOP_PYTHON=<path>      the laptop's Windows python.exe (stdlib only)       [remote mode]
#   SO101_LAPTOP_ROOT=<dir>         Windows folder holding the checkout + .venv-bridge  [remote mode]
#   SO101_WSL_USER=<user>           WSL user that runs perception                       [remote mode]
#   SO101_LAPTOP_ARGS="..."         more laptop_start.py flags (--distro, --wsl-home, --wsl-aspire, --key-file, ...)
#   ANTHROPIC_API_KEY=...           [local mode] or export it, or save it in the macOS keychain as "anthropic-api-key"
# Extra arguments go to the bridge, e.g. --llm mock.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi

if [ -n "${SO101_LAPTOP:-}" ]; then
  : "${SO101_LAPTOP_PYTHON:?set SO101_LAPTOP_PYTHON in .env (the laptop's python.exe)}"
  : "${SO101_LAPTOP_ROOT:?set SO101_LAPTOP_ROOT in .env (the laptop folder holding the checkout)}"
  : "${SO101_WSL_USER:?set SO101_WSL_USER in .env (the laptop's WSL user)}"
  # The laptop's ssh shell is PowerShell: a quoted exe path followed by flags does not parse there, so the python
  # and root paths go unquoted (they must not contain spaces).
  # shellcheck disable=SC2086
  ssh "$SO101_LAPTOP" "$SO101_LAPTOP_PYTHON -u - --root $SO101_LAPTOP_ROOT --wsl-user $SO101_WSL_USER ${SO101_LAPTOP_ARGS:-} $*" \
    < scripts/laptop_start.py | sed -n '/@@/,$p' | sed 1d
  # Two bridges answering the same station fight over every chunk, and a local one would hold :8106.
  for p in $(pgrep -f "so101_adapter.realrun.bridge" || true); do
    echo "stopping the local bridge (pid $p): the bridge now runs on $SO101_LAPTOP"; kill "$p"
  done
  sleep 1
  for port in 8104 8105 8106; do
    if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then echo "localhost:$port already open"; continue; fi
    ssh -f -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
        -L $port:127.0.0.1:$port "$SO101_LAPTOP" >/dev/null 2>&1 \
      && echo "localhost:$port -> $SO101_LAPTOP" || echo "tunnel $port FAILED"
  done
  exit 0
fi

if [ -z "${ANTHROPIC_API_KEY:-}" ] && command -v security >/dev/null; then    # macOS keychain, if present
  ANTHROPIC_API_KEY="$(security find-generic-password -s anthropic-api-key -w 2>/dev/null || true)"
  export ANTHROPIC_API_KEY
fi
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "No Anthropic key: export ANTHROPIC_API_KEY, put it in .env, or (macOS) save it once with:"
  echo "  security add-generic-password -s anthropic-api-key -a \"\$USER\" -w"
  exit 1
fi
# The perception servers the bridge's tools call always come up with it, and the bridge starts only once all three
# models answer: Depth Anything 3 + Contact-GraspNet (vision server, :8107, plan_grasp) and SAM3 (:8115,
# localize_object / plan_grasp(description=...)). Servers already running are reused. Logs: runs/real/*_server.log.
mkdir -p runs/real
vision_ok() { curl -s --max-time 2 http://127.0.0.1:8107/health | grep -q '"da3", "graspnet"'; }
sam3_ok()   { curl -s --max-time 2 http://127.0.0.1:8115/health | grep -q '"loaded": true'; }
if ! vision_ok; then
  if ! lsof -nP -iTCP:8107 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "starting Depth Anything 3 + Contact-GraspNet on :8107 (log: runs/real/vision_server.log)"
    nohup scripts/start_vision.sh >> runs/real/vision_server.log 2>&1 &
  fi
fi
if ! sam3_ok && ! lsof -nP -iTCP:8115 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "starting SAM3 on :8115 (log: runs/real/sam3_server.log)"
  nohup .venv-sam3/bin/python -u so101_adapter/realrun/sam3_server.py >> runs/real/sam3_server.log 2>&1 &
fi
echo -n "waiting for DA3, Contact-GraspNet and SAM3 to load"
for i in $(seq 1 120); do                       # up to 4 minutes (first load of the weights)
  if vision_ok && sam3_ok; then echo; echo "DA3 + Contact-GraspNet (:8107) and SAM3 (:8115) ready"; break; fi
  if [ "$i" -eq 120 ]; then
    echo; vision_ok || echo "vision server not ready: see runs/real/vision_server.log"
    sam3_ok || echo "SAM3 not ready: see runs/real/sam3_server.log"
    echo "bridge NOT started"; exit 1
  fi
  echo -n "."; sleep 2
done
exec .venv-capx/bin/python -m so101_adapter.realrun.bridge "$@"
