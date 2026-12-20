"""Generate and independently re-open the live-index VTC22 revision."""
from pathlib import Path
from types import FunctionType
import argparse
import json

import vtc22_deploy as old
from gdn21_deploy import edit, read_source, sha, MANIFEST


HERE=Path(__file__).resolve().parent
BASE="3e929ab5932bbc50bd5062a036b6ceea9a5988d629eb4a34b1776dcf1a10d5bc"
OLD="fdef49e6db2bea0074245c2355da6bb392fea6fb25478edcde417d419a615326"
NEW="6a26567806c2e38f15f535ffdf678994b64a988ab3fc19041cc6742a7d20dc43"


def render(parent):
    d=old.render(parent)
    if sha(d[MANIFEST])!=BASE or sha(d["vtc22.py"])!=OLD:
        raise ValueError("unexpected base deployment")
    base=json.loads(d.pop(MANIFEST))
    d["vtc22.py"]=read_source(HERE/"vtc22b.py",NEW)
    for k in ("vtc22_audit.py","tw_live.py"):
        d[k]=edit(d[k],OLD,NEW)
    for k,b in d.items():
        if k.endswith(".py"):
            compile(b,k,"exec")
    base.update(live_index_parent=BASE,generator22b=sha(read_source(Path(__file__),lf=True)),
                files={k:sha(b) for k,b in d.items()})
    d[MANIFEST]=(json.dumps(base,sort_keys=True,indent=2)+"\n").encode()
    return d


deploy=FunctionType(old.deploy.__code__,dict(vars(old),render=render))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","check"))
    p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    print(json.dumps(deploy(args.parent,args.output,args.action=="build"),sort_keys=True))
