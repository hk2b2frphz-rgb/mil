#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
STACK="$ROOT/local-llm"
STATE="$ROOT/.local"
source "$STACK/config/default.env"
if [[ -f "$STATE/config.env" ]]; then source "$STATE/config.env"; fi
mkdir -p "$STATE"/{models,logs,agent,research}
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
# No global credentials, home mounts, published port, or Docker socket in runtime.
dc() { docker "$@"; }
py() { python3 "$@"; }
need_server() {
  [[ $(dc inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null) == true ]] || {
    echo '先に bash scripts/start_server.sh を実行してください' >&2; exit 1;
  }
}
