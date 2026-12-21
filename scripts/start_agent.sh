#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
need_server
args=()
[[ -t 0 && -t 1 ]] && args+=(-it) || args+=(-i)
dc exec "${args[@]}" -w /work "$CONTAINER" pi --provider local --model glimmer-local "$@"
