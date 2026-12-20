"""Independent Q32 composition: ALT22 three-piece residuals + live VTC GDN placement."""
import argparse
import json
from pathlib import Path
from types import FunctionType

import alt22_deploy as alt
import vtc22b_deploy as vtc
from gdn21_deploy import edit, read_source, sha, MANIFEST


ALT="8b868c02348c3b11c73c0f23a90ad252e7f132e0cb7b7fb6e851201d28fed24c"
VTC="f711277ac27ae1320e5d5ec1cd9e4f510cf219ccd4bbd8ed8583aed068271282"


def compose(left,right):
    if sha(left[MANIFEST])!=ALT or sha(right[MANIFEST])!=VTC:
        raise ValueError("unapproved ALT or VTC source")
    for f in set(left).intersection(right)-{MANIFEST,"tw_live.py","audit_live.py",
                                           "verify.json","measure.json"}:
        if f!="tw_lean.py" and left[f]!=right[f]:
            raise ValueError("different parent "+f)
    out=dict(right)
    base=json.loads(out.pop(MANIFEST))
    out["tw_lean.py"]=left["tw_lean.py"]
    out["tw_live.py"]=edit(left["tw_live.py"],"    cache={}",
                           vtc.old.HOOK.replace("__PIN__",vtc.NEW))
    if (out["tw_live.py"].count(b"direct.register(")!=1 or
            out["tw_live.py"].count(b"input_checks=len(inputs)")!=1 or
            sha(out["vtc22.py"])!=vtc.NEW):
        raise ValueError("hook or verification drift")
    compile(out["tw_live.py"],"tw_live.py","exec")
    base.update(alt22_residual=ALT,vtc22_live=VTC,alt22_actual_input_checks_per_verified_step=189,
                composer=sha(read_source(Path(__file__),lf=True)),
                files={k:sha(b) for k,b in out.items()})
    out[MANIFEST]=(json.dumps(base,sort_keys=True,indent=2)+"\n").encode()
    return out


def render(parent):
    return compose(alt.render(parent),vtc.render(parent))


deploy=FunctionType(alt.deploy.__code__,dict(vars(alt),render=render))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","check","proof"))
    p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--owner",type=Path)
    args=p.parse_args()
    if (args.action=="proof")!=bool(args.owner):
        p.error("proof requires a verification owner")
    doc=deploy(args.parent,args.output,args.action=="build")
    if args.owner:
        doc=alt.proof(args.owner,args.output,doc)
    print(json.dumps(doc,sort_keys=True))
