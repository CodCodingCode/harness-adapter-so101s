#!/usr/bin/env bash
# Start the station bridge (ASPIRE / CaP-X with Claude). The key comes from ANTHROPIC_API_KEY in this terminal, or
# from .env here (ANTHROPIC_API_KEY=..., gitignored), or from the macOS keychain item "anthropic-api-key" (save it once:
#   security add-generic-password -s anthropic-api-key -a "$USER" -w
# ). Extra arguments go to the bridge, e.g. --llm mock.
set -euo pipefail
cd "$(dirname "$0")/.."
# Default since 2026-12-04: the whole stack runs ON THE ROBOT LAPTOP (no camera lag over the Tailscale relay):
# DA3 + Contact-GraspNet + SAM3 in its WSL, the bridge on its Windows side, then tunnels so the station page and the
# program panel stay at localhost here. `--mac` runs the old Mac-side bridge instead (never both at once).
if [ "${1:-}" != "--mac" ]; then
  ssh dzkchen "C:\\Users\\dzkch\\AppData\\Local\\Programs\\Python\\Python312\\python.exe -u -" < scripts/laptop_start.py \
    | sed -n '/@@/,$p' | sed 1d
  exec scripts/mac_tunnels.sh
fi
shift
if [ -z "${ANTHROPIC_API_KEY:-}" ] && [ -f .env ]; then
  # .env (gitignored, chmod 600) holds ANTHROPIC_API_KEY=...
  set -a; . ./.env; set +a
fi
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  ANTHROPIC_API_KEY="$(security find-generic-password -s anthropic-api-key -w 2>/dev/null || true)"
  export ANTHROPIC_API_KEY
fi
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "No Anthropic key: export ANTHROPIC_API_KEY in this terminal, or save it once with:"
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
