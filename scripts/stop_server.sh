#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
dc logs "$CONTAINER" > "$STATE/logs/server.log" 2>&1 || true
dc stop -t 15 "$CONTAINER"
dc rm "$CONTAINER"
