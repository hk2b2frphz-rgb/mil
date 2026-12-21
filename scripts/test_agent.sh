#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
need_server
# Test in a separate work dir with no autoresearch playbook/extension.
dc exec "$CONTAINER" mkdir -p /state/home/agent-smoke
# No shell interpolation of the task; Pi must use its actual tools.
dc exec -w /state/home/agent-smoke "$CONTAINER" pi --no-extensions \
  --provider local --model glimmer-local --print \
  'Pythonのsmoke.pyを作成し、def add(a,b): return a-b を一旦書いてください。次にtest_smoke.pyを作りadd(17,25)==42をassertしてください。シェルでテストを実行し、失敗を解析しsmoke.pyを修正してください。再実行して成功を確認し、smoke-result.txtに42と書いてください。' \
  > "$STATE/logs/agent-smoke.log" 2>&1
dc exec -w /state/home/agent-smoke "$CONTAINER" python3 -c \
  'from smoke import add; from pathlib import Path; assert add(17,25)==42; assert Path("smoke-result.txt").read_text().strip()=="42"'
echo 'Pi smoke passed（ツール実行の詳細: .local/logs/agent-smoke.log）'
