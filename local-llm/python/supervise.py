"""Wall-clock/GPU guard independent of the LLM's continuation decisions."""
import argparse, json, os, signal, subprocess, time
from pathlib import Path

def terminate(p):
    if p.poll() is not None: return
    os.killpg(p.pid,signal.SIGINT)
    try: p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL); p.wait()

def supervise(command,seconds,out,min_free=0):
    out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic(); reason='completed'; p=None
    pidfile=out/'research-supervisor.pid';pidfile.write_text(str(os.getpid()))
    def stop(signum, frame): raise KeyboardInterrupt
    old={s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        with (out/'research-console.log').open('a') as log, (out/'gpu.jsonl').open('a') as gpu:
            p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while p.poll() is None:
                if time.monotonic()-started>=seconds: reason='time_limit'; break
                try:
                    q=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
                    gpu.write(json.dumps({'time':time.time(),'gpu':q.stdout.strip(),'returncode':q.returncode})+'\n');gpu.flush()
                    if q.returncode!=0 and min_free: reason='gpu_monitor_failed'; break
                    if min_free and any(float(row.split(',')[1])<min_free for row in q.stdout.splitlines()): reason='gpu_memory_limit'; break
                except (OSError,subprocess.TimeoutExpired):
                    if min_free: reason='gpu_monitor_failed'; break
                time.sleep(.5)
    except KeyboardInterrupt: reason='interrupted'
    finally:
        if p is not None: terminate(p)
        for s,h in old.items():signal.signal(s,h)
        pidfile.unlink(missing_ok=True)
    result={'reason':reason,'returncode':p.returncode if p else None,'seconds':time.monotonic()-started}
    (out/'research-status.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
    return 0 if reason=='completed' and p and p.returncode==0 else 2
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,required=True);p.add_argument('--min-free',type=int,default=512);p.add_argument('--out',type=Path,default=Path('/state/logs'));p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    if a.seconds<=0: p.error('seconds must be positive')
    cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    raise SystemExit(supervise(cmd,a.seconds,a.out,a.min_free))
