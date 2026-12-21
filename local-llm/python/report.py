import argparse, json
from pathlib import Path

def rows(path):
    result=[]
    if path.exists():
        for n,line in enumerate(path.read_text().splitlines(),1):
            try:
                row=json.loads(line)
                if 'run' in row and 'status' in row and 'metric' in row: result.append(row)
            except json.JSONDecodeError:
                print(f'注意: {path.name}:{n} の未完了JSON行を読み飛ばしました')
    return result

def render(records):
    lines=['# 実験レポート','','| Run | Status | MSE | 仮説・変更 |','|---:|---|---:|---|']
    for r in records:
        text=str(r.get('description','')).replace('|','\\|').replace('\n',' ')
        lines.append(f"| {r['run']} | {r['status']} | {r.get('metric','')} | {text} |")
    for r in records:
        asi=r.get('asi') or {}
        if asi:
            lines += ['',f"## Run {r['run']} の仮説・学び",'', '```json',json.dumps(asi,ensure_ascii=False,indent=2),'```']
    lines+=['','実験・推論はローカル実行。保持/復元はpi-autoresearchの履歴を参照。',
            '詳細な考察・次の仮説: .auto/prompt.md / .auto/ideas.md。',
            '中断理由とGPU履歴: .local/logs/research-status.json / gpu.jsonl。']
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('log',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    text=render(rows(a.log));a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(text);print(text)
