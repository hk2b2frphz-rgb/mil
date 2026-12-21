#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
py "$STACK/python/report.py" "$STATE/research/.auto/log.jsonl" "$STATE/logs/research-report.md"
