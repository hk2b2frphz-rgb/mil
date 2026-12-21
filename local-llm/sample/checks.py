import sys
from evaluate import predictions
# Basic I/O correctness independently of scalar score.
assert predictions(sys.argv[1],[]) == []
assert len(predictions(sys.argv[1],[0.0,1.0]))==2
print('I/O checks passed')
