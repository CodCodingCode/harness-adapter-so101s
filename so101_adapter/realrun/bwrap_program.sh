#!/bin/sh
# Run one model-written program (CaP-X / ASPIRE program mode) under bubblewrap: no network (own empty net namespace,
# so not even the station on 127.0.0.1), no home directory (the API key lives there), the system read-only, the
# program's folder read-only, a fresh tmpfs as the only writable place. stdin/stdout are the robot-call pipe to the
# bridge, which runs every call through RealExecutor's checks.
#   bwrap_program.sh <bwrap> <python> <program_dir>
# Same layout as integrations/pyrua/bwrap_launch.sh (laptop WSL: <bwrap> is the user-space ~/so101/bin/bwrap).
set -eu
BWRAP=$1; PY=$2; PROG=$3
VENV=$(dirname "$(dirname "$PY")")
PYHOME=$(dirname "$(dirname "$(readlink -f "$PY")")")
# uv venvs link through a version-alias folder (cpython-3.12-... -> cpython-3.12.16-...): bind that path too
LINK=$(readlink "$PY" || true)
case "$LINK" in /*) PYLINK=$(dirname "$(dirname "$LINK")") ;; *) PYLINK=$PYHOME ;; esac
exec "$BWRAP" --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --ro-bind-try /lib /lib --ro-bind-try /lib64 /lib64 --ro-bind-try /bin /bin \
  --ro-bind-try /etc/ld.so.cache /etc/ld.so.cache \
  --ro-bind "$VENV" "$VENV" --ro-bind "$PYHOME" "$PYHOME" --ro-bind "$PYHOME" "$PYLINK" \
  --ro-bind "$PROG" /opt/program \
  --proc /proc --dev /dev --tmpfs /tmp --tmpfs /work --chdir /work \
  --setenv PATH /usr/bin:/bin --setenv HOME /work --setenv OPENBLAS_NUM_THREADS 1 --setenv PYTHONUTF8 1 \
  "$PY" -I /opt/program/program.py
