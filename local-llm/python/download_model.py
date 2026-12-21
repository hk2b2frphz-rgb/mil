"""Pinned public GGUF download with streaming SHA-256; weights never enter git."""
import argparse, hashlib, os, shutil, urllib.request
from pathlib import Path
REV = '3fd47b689ebdc2e160b537717cae869a85e1811a'
FILES = {
 'Q5': ('Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf', 21777060128, '875403b2b9fa8764ad62953b323f196814361ef3067f50e645f329f31869cb54'),
 'Q4': ('Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf', 15686273120, '638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa'),
 'draft': ('dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf', 1883987232, '06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9'),
}
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def valid(path, size, sha):
    return path.is_file() and path.stat().st_size == size and digest(path) == sha

def download(directory, item):
    name, size, sha = item; dst = directory / name
    if valid(dst, size, sha): print('検証済み:', name); return
    if shutil.disk_usage(directory).free < size + 2**30: raise RuntimeError('モデル保存用の空き容量不足')
    part = dst.with_suffix('.gguf.part')
    url = f'https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/{REV}/{name}'
    try:
        with urllib.request.urlopen(url, timeout=120) as response, part.open('wb') as out:
            shutil.copyfileobj(response, out, 8*1024*1024)
        if not valid(part, size, sha): raise RuntimeError('サイズ/SHA-256不一致: '+name)
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)
    print('取得・検証完了:', name)
if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('directory',type=Path); p.add_argument('--quant',choices=['Q5','Q4'],default='Q5'); p.add_argument('--draft',action='store_true'); a=p.parse_args()
    a.directory.mkdir(parents=True,exist_ok=True)
    download(a.directory, FILES[a.quant])
    if a.draft: download(a.directory, FILES['draft'])
