#!/usr/bin/env bash
# Start the vision server for the live bridge's plan_grasp tool: Depth Anything 3 + Contact-GraspNet, kept loaded,
# on 127.0.0.1:8107 only (so101_adapter/realrun/vision_server.py). Runs in .venv-vision (torch). No API calls.
set -euo pipefail
cd "$(dirname "$0")/.."
export CONTACT_GRASPNET_ROOT="${CONTACT_GRASPNET_ROOT:-$PWD/../ASPIRE/third_party/contact_graspnet_pytorch}"
exec .venv-vision/bin/python -m so101_adapter.realrun.vision_server "$@"
