#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
cd "$ROOT"
for f in scripts/*.sh; do bash -n "$f"; done
python3 -m compileall -q local-llm/python local-llm/sample tests
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 tests/pi_mock_integration.py
git diff --check
