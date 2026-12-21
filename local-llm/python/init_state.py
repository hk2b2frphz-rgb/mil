import json, shutil, sys
from pathlib import Path

def init(state, ctx, limit):
    stack=Path(__file__).resolve().parents[1]
    for name in ['home','agent','logs','research/.auto','research/.pi']:
        (state/name).mkdir(parents=True,exist_ok=True)
    work=state/'research'
    for name in ['candidate.py','training.json','AGENTS.md']:
        dst=work/name
        if not dst.exists(): shutil.copy2(stack/'sample'/name,dst)
    fixed={
      'measure.sh':'#!/bin/sh\nset -eu\nexec python3 /evaluation/evaluate.py /work/candidate.py\n',
      'checks.sh':'#!/bin/sh\nset -eu\npython3 /evaluation/checks.py /work/candidate.py\n',
      'config.json':json.dumps({'maxIterations':int(limit),'compactAtPercent':65},indent=2)+'\n',
    }
    for name,body in fixed.items():
        (work/'.auto'/name).write_text(body)
        (work/'.auto'/name).chmod(0o755 if name.endswith('.sh') else 0o644)
    prompt=work/'.auto/prompt.md'
    if not prompt.exists(): prompt.write_text((stack/'sample/prompt.md').read_text())
    model={'providers':{'local':{'baseUrl':'http://127.0.0.1:8084/v1','api':'openai-completions','apiKey':'local-only',
      'models':[{'id':'glimmer-local','name':'Glimmer local Q5/Q4','reasoning':True,'input':['text'],
      'contextWindow':int(ctx),'maxTokens':min(4096,int(ctx)//2),
      'cost':{'input':0,'output':0,'cacheRead':0,'cacheWrite':0},
      'samplingParams':{'temperature':1.0,'top_p':0.95,'top_k':64,'chat_template_kwargs':{'reasoning_effort':'high'}}}]}}}
    (state/'agent/models.json').write_text(json.dumps(model,indent=2))
    (state/'agent/settings.json').write_text(json.dumps({'defaultProvider':'local','defaultModel':'glimmer-local',
      'retry':{'enabled':True,'maxRetries':3,'baseDelayMs':2000},
      'packages':['/opt/stack/node_modules/pi-autoresearch'],
      'extensions':['/opt/stack/extensions/guard.ts'],
      'enabledModels':['local/glimmer-local']},indent=2))
if __name__=='__main__': init(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
