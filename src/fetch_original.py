"""Authorized read-only official checkpoint download; never save token."""
import argparse,concurrent.futures,getpass,hashlib,json,os,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--token-stdin',action='store_true')
p.add_argument('--dir',type=Path,default=Path('functiongemma_original'))
args=p.parse_args()
m=json.loads(Path('configs/functiongemma_checkpoint_manifest.json').read_text())
assert m['repo']=='google/functiongemma-270m-it' and m['revision']=='39eccb091651513a5dfb56892d3714c1b5b8276c'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pending=[(n,h) for n,h in m['sha256'].items() if not (args.dir/n).is_file() or sha(args.dir/n)!=h]
if not pending:print('All original hashes already verified');sys.exit(0)
token=sys.stdin.readline().strip() if args.token_stdin else os.environ.get('HF_TOKEN') or getpass.getpass('Authorized HF read token: ')
assert token.startswith('hf_'),'Missing read token'
import requests
args.dir.mkdir(parents=True,exist_ok=True)
def fetch(item):
    name,h=item
    path=args.dir/name;tmp=args.dir/(name+'.partial')
    url=f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{name}"
    with requests.get(url,headers={'Authorization':'Bearer '+token},stream=True,timeout=(30,180),allow_redirects=True) as r:
        if r.status_code!=200:raise RuntimeError(f'Official download failed for {name}: HTTP {r.status_code}')
        with tmp.open('wb') as f:
            for buf in r.iter_content(chunk_size=1024*1024):
                if buf:f.write(buf)
        assert sha(tmp)==h,'Hash mismatch: '+name
        tmp.replace(path)
    print('Verified',name,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for future in concurrent.futures.as_completed([pool.submit(fetch,x) for x in pending]):future.result()
assert all(sha(args.dir/n)==h for n,h in m['sha256'].items())
print('All original model files verified; no credential stored')
