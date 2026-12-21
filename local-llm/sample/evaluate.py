"""Trusted scorer. Candidate is a separate process, never imported into evaluator."""
import json, math, subprocess, sys
from pathlib import Path

def predictions(candidate, xs):
    p=subprocess.run([sys.executable,'-I',str(Path(candidate).resolve())],input=json.dumps(xs),
                     text=True,capture_output=True,timeout=15)
    if p.returncode: raise ValueError('candidate failed: '+p.stderr[-1500:])
    if len(p.stdout)>100000: raise ValueError('oversized output')
    ys=json.loads(p.stdout)
    if not isinstance(ys,list) or len(ys)!=len(xs) or any(type(y) not in (int,float) or not math.isfinite(y) or abs(y)>1e12 for y in ys):
        raise ValueError('invalid predictions')
    return ys

def score(candidate):
    # Synthetic public example; replace only by an operator for a new research task.
    xs=[-4.5,-2.25,-0.5,0.25,1.75,4.25,7.5]
    ys=predictions(candidate,xs)
    return sum((y-(2*x+1))**2 for x,y in zip(xs,ys))/len(xs)
if __name__=='__main__': print(f'METRIC mse={score(sys.argv[1]):.12g}')
