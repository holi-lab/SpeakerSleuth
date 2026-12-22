# Shared by the run scripts. Source it, do not execute it.
#
#   PYTHON=/path/to/env/bin/python   interpreter to use (default: python on PATH)
#   DRY_RUN=1                        print the commands without running them
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"

run() {
  echo "+ $*"
  if [ "${DRY_RUN:-0}" != "1" ]; then
    "$@"
  fi
}
