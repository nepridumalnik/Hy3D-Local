#!/usr/bin/env bash
# Create/refresh the MCP server venv. Idempotent.
#   ./setup.sh            # create venv, install deps, health-check ComfyUI
#   ./setup.sh --check    # only verify
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
PYTHON="${PYTHON:-python3}"
CHECK=0
[[ "${1:-}" == "--check" ]] && CHECK=1

say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
ok() { printf '\033[1;32m   ok: %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m!! %s\033[0m\n' "$*"; }
die() { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

say "Venv: $VENV"
if [[ ! -x "$VENV/bin/python" ]]; then
  [[ $CHECK -eq 1 ]] && die "venv missing (run ./setup.sh)"
  "$PYTHON" -m venv "$VENV"
  ok "created"
else
  ok "present"
fi

if [[ $CHECK -eq 0 ]]; then
  say "Dependencies"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -r "$HERE/requirements.txt"
  ok "mcp installed ($("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("mcp"))'))"
fi

say "ComfyUI health"
"$VENV/bin/python" "$HERE/cli.py" status || warn "ComfyUI is not reachable; start it, then rerun"

say "Done"
cat <<EOF
Add to the project that should generate assets (absolute paths!):

  "mcp": {
    "hy3d": {
      "type": "local",
      "command": ["$VENV/bin/python", "$HERE/server.py"],
      "enabled": true,
      "environment": { "HY3D_COMFYUI_URL": "http://127.0.0.1:8188" }
    }
  }
EOF