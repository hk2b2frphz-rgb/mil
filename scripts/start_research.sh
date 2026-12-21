#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
need_server
# A distinct local-only repository: no origin or credential is copied.
dc exec "$CONTAINER" python3 /opt/stack/python/init_research.py
# Host lock prevents two sessions editing the same candidate/worktree.
exec 9>"$STATE/research.lock"
flock -n 9 || { echo '研究セッションが実行中です'; exit 1; }
# The SDK resumes the most recent research session tree.
# Deadline applies to each invocation, including reasoning and retries.
set +e
dc exec "$CONTAINER" python3 /opt/stack/python/supervise.py \
  --seconds "$MAX_SECONDS" --min-free "$MIN_FREE_VRAM_MB" -- \
  node /opt/stack/research.mjs
status=$?
set -e
bash "$ROOT/scripts/research_results.sh"
exit "$status"
