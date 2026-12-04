#!/usr/bin/env bash
# Start the SAM3 segmentation server for the live bridge (so101_adapter/realrun/sam3_server.py) on 127.0.0.1:8115,
# on this Mac's GPU (MPS), unless one is already answering. Log: runs/real/sam3_server.log.
# The bridge's localize_object / plan_grasp(description=...) use it (SO101_SAM3_URL to point elsewhere, e.g. the
# laptop's RTX 4080 running ASPIRE's own CUDA service).
set -euo pipefail
cd "$(dirname "$0")/.."
if curl -s --max-time 2 http://127.0.0.1:8115/health | grep -q '"ok": true'; then
  echo "SAM3 already up on :8115"; exit 0
fi
nohup .venv-sam3/bin/python -u so101_adapter/realrun/sam3_server.py >> runs/real/sam3_server.log 2>&1 &
for _ in $(seq 1 60); do
  sleep 2
  if curl -s --max-time 2 http://127.0.0.1:8115/health | grep -q '"ok": true'; then echo "SAM3 up on :8115"; exit 0; fi
done
echo "SAM3 did not come up: see runs/real/sam3_server.log"; exit 1
