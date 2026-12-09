#!/usr/bin/env bash
# Read-only watch of preparation, active workers, results, and failures.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
py="${MAX_VENV:-$MAX_HOME/venv-cu128}/bin/python"
if [[ ! -x "$py" ]]; then
  py="$(command -v python3)"
fi
if [[ ! -t 1 || ${TERM:-dumb} == dumb || -n "${NO_COLOR:-}" ]]; then
  exec "$py" -m depthModelMax.v5.launch monitor "$@"
fi

redraw=1
for arg in "$@"; do
  if [[ "$arg" == --once ]]; then
    redraw=0
  fi
done

# The pipe makes Python see a non-terminal, so redraw the live display here.
"$py" -m depthModelMax.v5.launch monitor "$@" | awk -v redraw="$redraw" '
  BEGIN { esc = sprintf("%c", 27) }
  {
    color = ""
    if ($0 == "DepthModelMax V5") {
      if (redraw) printf "%s[H%s[2J", esc, esc
      color = "1;36"
    } else if (/^(\[failed\]|failed[[:space:]]|Reason:|Supervisor exited)/) {
      color = "1;31"
    } else if (/^(\[running\]|running \||complete \||GPU [0-9]+  train:)/) {
      color = "1;32"
    } else if (/^(\[GPU preflight\]|\[waiting |\[preparing |\[checking |\[recovering |Stop requested|skipped |cancelled |incomplete \||.*official reference parity failed)/) {
      color = "1;33"
    } else if (/^(GPU [0-9]+ |[[:space:]]+step |[[:space:]]+validation AbsRel|Paper package:)/) {
      color = "36"
    }
    if (color != "") printf "%s[%sm%s%s[0m\n", esc, color, $0, esc
    else print
    fflush()
  }
'
