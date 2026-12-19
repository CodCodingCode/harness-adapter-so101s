#!/bin/sh
# Start the PyRUA cell process under bubblewrap: no network (own empty net namespace), no home directory (the API
# key lives there), the system read-only, a fresh tmpfs as the only writable place.
#   bwrap_launch.sh <bwrap> <python> <code_dir> <pyrualean_src>
# <code_dir> holds cell_server.py and so101_pyrua_robot.py. Used on Linux and in the laptop's WSL (no sudo there:
# <bwrap> is a user-space copy, ~/so101/bin/bwrap, from `apt-get download bubblewrap`).
set -eu
BWRAP=$1; PY=$2; CODE=$3; SRC=$4
VENV=$(dirname "$(dirname "$PY")")
PYHOME=$(dirname "$(dirname "$(readlink -f "$PY")")")
# uv venvs link through a version-alias folder (cpython-3.12-... -> cpython-3.12.16-...): bind that path too
LINK=$(readlink "$PY" || true)
case "$LINK" in /*) PYLINK=$(dirname "$(dirname "$LINK")") ;; *) PYLINK=$PYHOME ;; esac
exec "$BWRAP" --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --ro-bind-try /lib /lib --ro-bind-try /lib64 /lib64 --ro-bind-try /bin /bin \
  --ro-bind-try /etc/ld.so.cache /etc/ld.so.cache \
  --ro-bind "$VENV" "$VENV" --ro-bind "$PYHOME" "$PYHOME" --ro-bind "$PYHOME" "$PYLINK" \
  --ro-bind "$CODE" /opt/so101pyrua --ro-bind "$SRC" /opt/pyrualean \
  --proc /proc --dev /dev --tmpfs /tmp --tmpfs /work --chdir /work \
  --setenv PATH /usr/bin:/bin --setenv HOME /work --setenv OPENBLAS_NUM_THREADS 1 \
  "$PY" -I /opt/so101pyrua/cell_server.py /opt/pyrualean /work/ws
