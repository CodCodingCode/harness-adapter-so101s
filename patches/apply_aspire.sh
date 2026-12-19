#!/usr/bin/env bash
# Apply this folder's patches to an ASPIRE checkout (default: ../ASPIRE next to this folder). Idempotent:
# a patch that is already in place is reported and skipped. Use it again after pulling a newer ASPIRE.
#   scripts/patch_aspire.sh [/path/to/ASPIRE]
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ASPIRE="${1:-$HERE/../ASPIRE}"
for patch in aspire-libero-init-states-fix.patch aspire-so101.patch; do
  if git -C "$ASPIRE" apply --reverse --check "$HERE/patches/$patch" 2>/dev/null; then
    echo "already applied: $patch"
  else
    git -C "$ASPIRE" apply "$HERE/patches/$patch"
    echo "applied: $patch"
  fi
done
