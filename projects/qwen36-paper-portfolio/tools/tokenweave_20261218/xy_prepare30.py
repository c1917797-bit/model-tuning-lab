"""Materialize isolated kernel sources without exposing the independent evaluator."""
from pathlib import Path
import argparse
import hashlib
import json

HERE=Path(__file__).resolve().parent


def prepare(dst):
    dst.mkdir(mode=0o700,parents=False,exist_ok=False)
    raw=(HERE/'xy_linear30.py').read_bytes().replace(b'\r\n',b'\n')
    marker=b'\nGROUP = 1\n'
    if raw.count(marker)!=1:
        raise ValueError("ambiguous swizzle")
    src={"native":(HERE/'xy_native30.py').read_bytes()}
    for group in (1,4,8):
        src[f'g{group}']=raw.replace(marker,f'\nGROUP = {group}\n'.encode())
    result={}
    for d,content in src.items():
        compile(content,d,'exec')
        p=dst/d/'xy_linear30.py'
        p.parent.mkdir(mode=0o700)
        with p.open('xb') as f:
            f.write(content)
        result[d]=hashlib.sha256(content).hexdigest()
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('destination',type=Path)
    print(json.dumps(prepare(p.parse_args().destination),sort_keys=True))
