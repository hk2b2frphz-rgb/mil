#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
if dc inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "既存コンテナがあります。状態確認: docker logs $CONTAINER。再設定: bash scripts/stop_server.sh"; exit 1
fi
[[ -f "$STATE/models/Muse-Glimmer-1.5-30B-UD-${QUANT}_K_XL.gguf" ]] || { echo 'モデルを先に取得してください'; exit 1; }
[[ "$DFLASH" == 0 || -f "$STATE/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" ]] || { echo 'DFlashモデルを先に取得してください'; exit 1; }
py "$STACK/python/init_state.py" "$STATE" "$CTX" "$MAX_ITERATIONS"
dc run -d --name "$CONTAINER" --network none --gpus "device=$GPU_DEVICE" \
  --read-only --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" --pids-limit 512 --shm-size 1g \
  --tmpfs /tmp:rw,nosuid,nodev,size=1g,mode=1777 \
  --mount "type=bind,src=$STATE/agent,dst=/state/agent" \
  --mount "type=bind,src=$STATE/home,dst=/state/home" \
  --mount "type=bind,src=$STATE/logs,dst=/state/logs" \
  --mount "type=bind,src=$STATE/models,dst=/models,readonly" \
  --mount "type=bind,src=$STATE/research,dst=/work" \
  --mount "type=bind,src=$STACK/sample,dst=/evaluation,readonly" \
  --mount "type=bind,src=$STATE/research/training.json,dst=/work/training.json,readonly" \
  --mount "type=bind,src=$STATE/agent/models.json,dst=/state/agent/models.json,readonly" \
  --mount "type=bind,src=$STATE/agent/settings.json,dst=/state/agent/settings.json,readonly" \
  --mount "type=bind,src=$STATE/research/.pi,dst=/work/.pi,readonly" \
  --mount "type=bind,src=$STATE/research/.auto/measure.sh,dst=/work/.auto/measure.sh,readonly" \
  --mount "type=bind,src=$STATE/research/.auto/checks.sh,dst=/work/.auto/checks.sh,readonly" \
  --mount "type=bind,src=$STATE/research/.auto/config.json,dst=/work/.auto/config.json,readonly" \
  -e "QUANT=$QUANT" -e "CTX=$CTX" -e "BATCH=$BATCH" -e "UBATCH=$UBATCH" \
  -e "GPU_LAYERS=$GPU_LAYERS" -e "DFLASH=$DFLASH" -e "THREADS=$THREADS" "$IMAGE"
# No host port is published. API clients enter the container network via docker exec.
if ! dc exec "$CONTAINER" python3 /opt/stack/python/wait_server.py; then
  dc logs "$CONTAINER" > "$STATE/logs/server-start-failed.log" 2>&1
  echo '起動失敗。 .local/logs/server-start-failed.log を確認してください'; exit 1
fi
echo 'API ready: コンテナ内 http://127.0.0.1:8084/v1'
