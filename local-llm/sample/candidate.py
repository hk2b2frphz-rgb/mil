"""Predict y for a JSON array of x on stdin; emit only a JSON array on stdout."""
import json, sys
xs = json.load(sys.stdin)
print(json.dumps([0.0 for x in xs]))
