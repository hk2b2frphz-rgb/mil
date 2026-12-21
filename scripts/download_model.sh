#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
args=("$STATE/models" --quant "$QUANT")
[[ "$DFLASH" == 0 ]] || args+=(--draft)
py "$STACK/python/download_model.py" "${args[@]}"
