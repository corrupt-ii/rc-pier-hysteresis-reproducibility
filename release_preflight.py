"""Validate the fixed release snapshot and optionally stage only approved manifest paths. No network or push."""
from pathlib import Path, PurePosixPath
import argparse, csv, hashlib, subprocess, sys, zipfile, io
ROOT=Path(__file__).resolve().parent

def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT).decode('utf-8',errors='strict')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--stage',action='store_true'); a=p.parse_args()
    with (ROOT/'SHA256SUMS.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    paths=[]
    for r in rows:
        name=r['relative_path']; rel=PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or name in paths or '.git' in rel.parts or '\\' in name: raise SystemExit('Unsafe manifest path: '+name)
        path=ROOT/name
        if not path.is_file() or path.is_symlink() or ROOT not in path.resolve().parents: raise SystemExit('Missing/unsafe file: '+name)
        b=path.read_bytes()
        if len(b)!=int(r['bytes']) or hashlib.sha256(b).hexdigest()!=r['sha256']: raise SystemExit('Hash/size mismatch: '+name)
        if name.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                if z.testzip(): raise SystemExit('Nested archive failed: '+name)
        paths.append(name)
    allowed=set(paths)|{'SHA256SUMS.csv'}
    print(f'PASS: {len(paths)}/{len(paths)} manifest entries verified.')
    if not a.stage:
        print('Validation only. No Git operations performed.'); return
    if Path(git('rev-parse','--show-toplevel').strip()).resolve()!=ROOT: raise SystemExit('Initialize Git in the extracted package root only.')
    tracked=set(git('ls-files','-z').split('\0'))-{''}
    if tracked-allowed: raise SystemExit('STOP: unrelated tracked/staged files: '+repr(sorted(tracked-allowed)))
    for name in sorted(allowed): subprocess.run(['git','add','--',name],cwd=ROOT,check=True)
    staged=set(git('ls-files','-z').split('\0'))-{''}
    if staged!=allowed: raise SystemExit('Index file list mismatch; do not commit.')
    for name in sorted(allowed):
        blob=subprocess.check_output(['git','show',':'+name],cwd=ROOT)
        if blob!=(ROOT/name).read_bytes(): raise SystemExit('Index bytes differ: '+name)
    print(f'PASS: {len(staged)} files staged and index bytes verified. No commit or push performed.')
    print('Private review only; author/rights approval still required before any remote upload or public release.')
if __name__=='__main__': main()
