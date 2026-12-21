#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
py "$STACK/python/check_env.py" "$STATE" "$GPU_DEVICE"
