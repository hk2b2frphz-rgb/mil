#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
need_server
run="inference-${QUANT}-dflash${DFLASH}-$(date -u +%Y%m%dT%H%M%SZ)"
dc exec "$CONTAINER" python3 /opt/stack/python/api_test.py --out "/state/logs/$run" "$@"
cp "$STATE/config.env" "$STATE/logs/$run/config.env"
dc logs "$CONTAINER" > "$STATE/logs/server.log" 2>&1
