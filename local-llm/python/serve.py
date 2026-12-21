import os

def command(env):
    q=env.get('QUANT','Q5')
    if q not in ('Q5','Q4'): raise ValueError('QUANT must be Q5 or Q4')
    cmd=['/opt/engine/build/bin/llama-server','-m',f'/models/Muse-Glimmer-1.5-30B-UD-{q}_K_XL.gguf',
         '--alias','glimmer-local','--host','127.0.0.1','--port','8084','--jinja','--metrics','-fit','off',
         '-c',env.get('CTX','8192'),'--parallel','1','--kv-unified','-fa','on',
         '-ctk','f16','-ctv','f16','-ngl',env.get('GPU_LAYERS','99'),
         '-b',env.get('BATCH','512'),'-ub',env.get('UBATCH','256'),'-t',env.get('THREADS','8'),
         '--temp','1.0','--top-p','0.95','--top-k','64']
    if env.get('DFLASH','0')=='1':
        cmd += ['-md','/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
                '--spec-type','draft-dflash','--spec-draft-n-max','7',
                '--spec-draft-ubatch','256','-ctkd','f16','-ctvd','f16']
    return cmd
if __name__ == '__main__':
    cmd=command(os.environ); print('Starting:',cmd,flush=True); os.execv(cmd[0],cmd)
