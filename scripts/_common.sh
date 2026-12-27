# Shared by the run scripts. Source it, do not execute it.
#
#   PYTHON=/path/to/env/bin/python   interpreter to use (default: python on PATH)
#   DRY_RUN=1                        print the commands without running them
#
# A command that fails does not stop the ones after it; the script then exits with status 1.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
FAILED=0
trap '[ "$FAILED" = 0 ] || exit 1' EXIT

run() {
  echo "+ $*"
  if [ "${DRY_RUN:-0}" != "1" ]; then
    "$@" || { FAILED=1; echo "FAILED: $*" >&2; }
  fi
}
