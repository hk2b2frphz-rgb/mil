#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
command -v docker >/dev/null || { echo 'READMEのDocker Engine導入手順を先に実施してください'; exit 1; }
[[ -f "$STATE/config.env" ]] || cp "$STACK/config/default.env" "$STATE/config.env"
dc build --build-arg "BUILD_JOBS=$BUILD_JOBS" -t "$IMAGE" "$STACK"
# Runtime test detects missing toolkit/driver; no claim based on nvcc alone.
dc run --rm --network none --gpus "device=$GPU_DEVICE" "$IMAGE" nvidia-smi
py "$STACK/python/init_state.py" "$STATE" "$CTX" "$MAX_ITERATIONS"
echo '構築完了。次は bash scripts/download_model.sh'
