"""Exercise real locked Pi + autoresearch with deterministic local OpenAI SSE.
This verifies harness/tool/Git integration, not model quality or CUDA kernels.
"""
import json, os, shutil, subprocess, tempfile, threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PI=ROOT/'local-llm/node_modules/.bin/pi'
class Server(BaseHTTPRequestHandler):
    actions=[]; seen=[]
    def log_message(self,*a):pass
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        Server.seen.append(body)
        action=Server.actions.pop(0) if Server.actions else ('text','検証完了')
        self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
        base={'id':'chatcmpl-mock','object':'chat.completion.chunk','created':1,'model':'glimmer-local'}
        def send(delta,finish=None):
            self.wfile.write(('data: '+json.dumps({**base,'choices':[{'index':0,'delta':delta,'finish_reason':finish}]})+'\n\n').encode());self.wfile.flush()
        send({'role':'assistant'})
        if action[0]=='text':send({'content':action[1]});send({},'stop')
        else:
            name,args=action
            advertised=[t['function']['name'] for t in body.get('tools',[])]
            if name not in advertised:
                raise AssertionError(f'{name} not in advertised tools {advertised}')
            send({'tool_calls':[{'index':0,'id':'call_'+str(len(Server.seen)),'type':'function','function':{'name':name,'arguments':json.dumps(args)}}]});send({},'tool_calls')
        self.wfile.write(b'data: [DONE]\n\n')
def run():
    if not PI.exists():raise SystemExit('npm ci --ignore-scripts --prefix local-llm を先に実行してください')
    (ROOT/'.local').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'.local') as tmp:
        d=Path(tmp);work=d/'work';agent=d/'agent';work.mkdir();agent.mkdir();(work/'.auto').mkdir()
        for name in ['candidate.py','training.json','AGENTS.md']:shutil.copy(ROOT/'local-llm/sample'/name,work/name)
        (work/'.auto/prompt.md').write_text('Optimize candidate.py for metric mse, direction lower. Use experiment_set, then experiment. Stop at 3 experiments.')
        (work/'.auto/config.json').write_text('{"maxIterations":3}')
        (work/'.auto/measure.sh').write_text(f'#!/bin/sh\nexec python3 {ROOT}/local-llm/sample/evaluate.py {work}/candidate.py\n');(work/'.auto/measure.sh').chmod(0o755)
        for args in [['init','-b','test'],['config','user.email','test@localhost'],['config','user.name','Test'],['add','candidate.py','training.json','AGENTS.md'],['commit','-m','baseline']]:
            subprocess.run(['git',*args],cwd=work,check=True,capture_output=True)
        Server.actions=[('experiment_set',{'metric_name':'mse','direction':'lower','name':'Mock regression test'}),
                        ('experiment',{'description':'baseline','command':'./.auto/measure.sh'}),
                        ('bash',{'command':"python3 - <<'PY'\nfrom pathlib import Path\np=Path('candidate.py');p.write_text(p.read_text().replace('0.0 for x','2*x+1 for x'))\nPY"}),
                        ('experiment',{'description':'fit linear','command':'./.auto/measure.sh'}),
                        ('bash',{'command':"python3 - <<'PY'\nfrom pathlib import Path\np=Path('candidate.py');p.write_text(p.read_text().replace('2*x+1 for x','0.0 for x'))\nPY"}),
                        ('experiment',{'description':'regression','command':'./.auto/measure.sh'}),('text','完了')]
        Server.seen=[];server=ThreadingHTTPServer(('127.0.0.1',0),Server);threading.Thread(target=server.serve_forever,daemon=True).start()
        subprocess.run(['python3',str(ROOT/'local-llm/python/init_state.py'),str(d/'generated'),'8192','3'],check=True)
        generated=json.loads((d/'generated/agent/models.json').read_text())
        generated['providers']['local']['baseUrl']=f'http://127.0.0.1:{server.server_port}/v1'
        (agent/'models.json').write_text(json.dumps(generated))
        (agent/'settings.json').write_text(json.dumps({'packages':[str(ROOT/'local-llm/node_modules/pi-autoresearch')],'extensions':[str(ROOT/'local-llm/extensions/guard.ts')]}))
        try:
            result=subprocess.run(['node',str(ROOT/'local-llm/research.mjs')],cwd=work,env={**os.environ,'PI_OFFLINE':'1','PI_CODING_AGENT_DIR':str(agent)},text=True,capture_output=True,timeout=90)
            (ROOT/'.local/logs').mkdir(exist_ok=True)
            (ROOT/'.local/logs/pi-mock.log').write_text(result.stdout+'\n'+result.stderr)
            assert result.returncode==0,result.stderr
            log=work/'.auto/log.jsonl'
            assert log.exists(), 'No experiments; requests='+str(len(Server.seen))+' stdout='+result.stdout+' stderr='+result.stderr
            records=[json.loads(s) for s in log.read_text().splitlines()]
            runs=[r for r in records if 'status' in r and 'metric' in r]
            assert [r['status'] for r in runs]==['keep','keep','discard'],runs
            assert '2*x+1 for x' in (work/'candidate.py').read_text(),'regression was not reverted'
            assert not Server.actions or Server.actions==[('text','完了')],Server.actions
            assert len(Server.seen)<=8,'loop exceeded maxIterations'
            # Re-open the same Pi session; the extension rehydrates persisted results.
            resumed=subprocess.run(['node',str(ROOT/'local-llm/research.mjs')],cwd=work,env={**os.environ,'PI_OFFLINE':'1','PI_CODING_AGENT_DIR':str(agent)},text=True,capture_output=True,timeout=30)
            assert resumed.returncode==0,resumed.stderr
            assert len([json.loads(s) for s in log.read_text().splitlines() if '"status"' in s])==3
            print('PASS: real Pi + pi-autoresearch local SSE, tools, keep/discard/revert, limit, session reload')
            smoke=d/'smoke';smoke.mkdir()
            Server.actions=[('write',{'path':'smoke.py','content':'def add(a,b): return a-b\n'}),
                            ('bash',{'command':'python3 -c "from smoke import add; assert add(17,25)==42"'}),
                            ('read',{'path':'smoke.py'}),
                            ('edit',{'path':'smoke.py','oldText':'return a-b','newText':'return a+b'}),
                            ('bash',{'command':'python3 -c "from smoke import add; assert add(17,25)==42"'}),
                            ('text','Fixed and tested')]
            Server.seen=[]
            smoke_result=subprocess.run([str(PI),'--agent-dir',str(agent),'--no-extensions','--provider','local','--model','glimmer-local','--print','Create, test and repair add()'],cwd=smoke,env={**os.environ,'PI_OFFLINE':'1'},text=True,capture_output=True,timeout=30)
            assert smoke_result.returncode==0,smoke_result.stderr
            assert 'return a+b' in (smoke/'smoke.py').read_text()
            assert not Server.actions
            assert 'AssertionError' in json.dumps(Server.seen), 'expected failing test feedback not sent to model'
            print('PASS: real Pi file write/read/edit, shell failure feedback, repair and rerun')
        finally:server.shutdown();server.server_close()
if __name__=='__main__':run()
