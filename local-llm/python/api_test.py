"""OpenAI chat/stream/tool round-trip checks and local benchmark artifacts."""
import argparse, json, subprocess, threading, time, urllib.request
from pathlib import Path
BASE='http://127.0.0.1:8084'

def post(base, messages, **kwargs):
    body={'model':'glimmer-local','messages':messages,'max_tokens':2048,
          'temperature':1.0,'top_p':0.95,'top_k':64,
          'chat_template_kwargs':{'reasoning_effort':'low'},**kwargs}
    req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    return urllib.request.urlopen(req,timeout=300)

def chat(base,messages,**kw):
    with post(base,messages,**kw) as r: return json.load(r)

def stream(base):
    start=time.perf_counter(); ttft=None; first_content=None; content=''; reasoning=''; usage={}; timings={}
    with post(base,[{'role':'user','content':'日本語で、機械学習の実験を再現可能にする方法を3点説明してください。'}],stream=True,stream_options={'include_usage':True}) as r:
        for raw in r:
            if not raw.startswith(b'data: '): continue
            payload=raw[6:].strip()
            if payload==b'[DONE]': break
            chunk=json.loads(payload)
            for choice in chunk.get('choices',[]):
                delta=choice.get('delta',{})
                c=delta.get('content') or ''; think=delta.get('reasoning_content') or delta.get('reasoning') or ''
                if (c or think) and ttft is None: ttft=time.perf_counter()-start
                if c and first_content is None: first_content=time.perf_counter()-start
                content+=c; reasoning+=think
            usage=chunk.get('usage') or usage; timings=chunk.get('timings') or timings
    elapsed=time.perf_counter()-start
    if ttft is None or not content.strip(): raise AssertionError('stream has no final content')
    if not any('\u3040'<=c<='\u30ff' for c in content): raise AssertionError('日本語の回答がありません')
    tokens=usage.get('completion_tokens')
    return {'ttft_seconds':ttft,'first_content_seconds':first_content,'elapsed_seconds':elapsed,'completion_tokens':tokens,
            'end_to_end_tokens_per_second':tokens/elapsed if tokens else None,
            'approx_decode_tokens_per_second':(tokens-1)/(elapsed-ttft) if tokens and elapsed>ttft else None,
            'server_timings':timings,'answer':content,'reasoning_chars':len(reasoning)}

def tools(base):
    spec=[{'type':'function','function':{'name':'add','description':'Add two integer numbers',
           'parameters':{'type':'object','properties':{'a':{'type':'integer'},'b':{'type':'integer'}},'required':['a','b'],'additionalProperties':False}}}]
    messages=[{'role':'user','content':'必ずaddツールを使って17と25を足してください。ツールの結果を受け取ってから日本語で答えてください。'}]
    response=chat(base,messages,tools=spec,tool_choice='required')
    assistant=response['choices'][0]['message']; calls=assistant.get('tool_calls')
    if not calls: raise AssertionError('structured tool_calls missing; ATEM文字列だけでは合格にしません')
    messages.append(assistant)
    for call in calls:
        assert call['function']['name']=='add'
        args=json.loads(call['function']['arguments'])
        assert set(args)=={'a','b'} and all(type(args[k]) is int for k in args)
        assert sorted(args.values())==[17,25]
        messages.append({'role':'tool','tool_call_id':call['id'],'content':str(args['a']+args['b'])})
    final=chat(base,messages,tools=spec,tool_choice='none')['choices'][0]['message']
    assert '42' in (final.get('content') or ''), 'Tool result was not incorporated'
    return {'calls':calls,'final':final}

def sample_gpu(stop,samples):
    while not stop.is_set():
        try:
            p=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
            samples.append({'time':time.time(),'values':p.stdout.strip(),'returncode':p.returncode})
        except (OSError,subprocess.TimeoutExpired): pass
        stop.wait(.2)

def run(base,out,repeats):
    out.mkdir(parents=True,exist_ok=True); stop=threading.Event(); samples=[]
    t=threading.Thread(target=sample_gpu,args=(stop,samples),daemon=True); t.start()
    result={'base_url':base,'warmup_runs':1,'measurement_runs':repeats,'status':'failed'}
    try:
        result['warmup']=stream(base)
        result['measurements']=[stream(base) for _ in range(repeats)]
        result['tool_calling']=tools(base)
        result['status']='passed'
        for endpoint in ['metrics','props']:
            try:
                with urllib.request.urlopen(base+'/'+endpoint,timeout=5) as response:
                    (out/(endpoint+'.txt')).write_bytes(response.read())
            except OSError: pass
    except Exception as e:
        result['error']=str(e); raise
    finally:
        stop.set(); t.join(timeout=6); result['gpu_samples']=samples
        used=[]
        for sample in samples:
            if sample['returncode']==0:
                for row in sample['values'].splitlines():
                    try: used.append(float(row.split(',')[0]))
                    except ValueError: pass
        result['gpu_peak_used_mib']=max(used) if used else None
        (out/'inference.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
        (out/'inference.md').write_text('# ローカル推論検証\n\n状態: '+result['status']+'\n\n```json\n'+json.dumps(result,indent=2,ensure_ascii=False)+'\n```\n')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',default=BASE);p.add_argument('--out',type=Path,default=Path('/state/logs'));p.add_argument('--repeats',type=int,default=3);a=p.parse_args()
    print(json.dumps(run(a.base,a.out,a.repeats),ensure_ascii=False,indent=2))
