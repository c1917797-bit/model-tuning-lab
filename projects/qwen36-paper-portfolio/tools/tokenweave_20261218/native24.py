"""Audit only. Preserve both native identities in state24's first-output check."""
from types import SimpleNamespace as NS
from collections import Counter
import json
import argparse
from pathlib import Path
import state24 as st
from state24 import check,private


def native_first(left,right):
    keys=st.prev.KEYS
    check((left["role"],right["role"])==("Aobs","Aobs") and
          all(left[k]!=right[k] for k in ("owner","trace_sha256","sse_set_sha256")) and
          all(set(arm["records"])==set(keys) for arm in (left,right)),"native pair identity")
    counts=Counter()
    for i,k in enumerate(keys):
        x,y=left["records"][k],right["records"][k]
        check((x["request"],x["prompt"])==(y["request"],y["prompt"]) and
              all((x[f]["width"],x[f]["dtype"])==(y[f]["width"],y[f]["dtype"])
                  for f in ("hidden","logits")),"request or ABI mismatch")
        for field in ("hidden","logits"):
            counts[("warm_same_" if i<2 else "same_")+field]+=int(x[field]==y[field])
    return dict(counts=counts)


def audit(ctx,ref,inspect,owner):
    # The sealed launcher used a helper designed for an Aobs/Bobs comparison.
    # Neither transport or worker may be relabelled as a candidate.
    proxy=NS(free=NS(first=NS(compare=native_first)))
    result,records=private(st.audit,p=proxy)(ctx,ref,inspect,owner)
    result["roles"]=["Aobs","Aobs"]
    result["auditor"]=st.digest(__file__)
    for field in ("hidden","logits"):
        key="warm_same_"+field
        result["gates"][key]=result["initial"][key]==2
    result["reproduced"]=all(result["gates"].values())
    return result,records


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("A","R"))
    for name in ("helpers","frozen","owner"):
        parser.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),required=True)
    opt=parser.parse_args()
    ctx,ref,_,inspect=st.setup(opt.helpers,opt.frozen,opt.arm)
    result,_=audit(ctx,ref,inspect,opt.owner)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if not result["reproduced"]:
        raise SystemExit(2)
