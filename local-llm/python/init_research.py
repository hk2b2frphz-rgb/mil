import subprocess
from pathlib import Path
work=Path('/work')
def git(*args):return subprocess.run(['git','-C',str(work),*args],check=True,text=True,capture_output=True)
if not (work/'.git').exists():
    git('init','-b','research/local')
    git('config','user.name','Local Research');git('config','user.email','research@localhost')
    (work/'.gitignore').write_text('.auto/\n.pi/\n__pycache__/\n*.pyc\n')
    git('add','candidate.py','training.json','AGENTS.md','.gitignore');git('commit','-m','Initialize local sample baseline')
if git('remote').stdout.strip():raise SystemExit('研究用Gitにremoteがあります。自動起動を拒否します')
# Make push impossible even if an agent adds a remote accidentally.
hooks=work/'.git/hooks'; hooks.mkdir(exist_ok=True)
hook=hooks/'pre-push';hook.write_text('#!/bin/sh\necho "Local research: push disabled" >&2\nexit 1\n');hook.chmod(0o755)
print('Local research repo ready; no remotes.')
