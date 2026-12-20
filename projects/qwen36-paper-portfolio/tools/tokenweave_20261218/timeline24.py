"""Cross the two original native orders without exporting IDs or trace values."""
import argparse
import json
from pathlib import Path
import compare24 as comp
import fixed24
import prefix22
import strict24
from state24 import digest,check,WANTED,prev

HERE=Path(__file__).resolve().parent


def through(x,y,ids_a,ids_r):
    check(len(x)==len(y)==len(ids_a)==len(ids_r)==512,"length")
    diff=next((i for i,(a,b) in enumerate(zip(ids_a,ids_r),1) if a!=b),None)
    def first(fn):
        return next((i for i,(a,b) in enumerate(zip(x,y),1)
                     if i<=(diff or 512) and fn(a)!=fn(b)),None)
    changes=prefix22.compare(x,y,diff)
    changes["both_proposed_different"]=next((i for i,(a,b) in enumerate(zip(x,y),1)
        if i<=(diff or 512) and a.draft is not None and b.draft is not None and a.draft!=b.draft),None)
    changes["proposal_presence"]=first(lambda z:z.draft is not None)
    changes["rows"]=first(lambda z:z.rows)
    changes["mixed"]=first(lambda z:z.mixed)
    def focus(i):
        a,b=x[i-1],y[i-1]
        return dict(position=i,roles=[a.role,b.role],both_proposed=all(
            z.draft is not None for z in (a,b)),draft_equal=a.draft==b.draft,
            acceptance=[a.accepted,b.accepted],mixed=[a.mixed,b.mixed],rows=[a.rows,b.rows])
    active=set(t for t in (diff,changes["draft"],changes["role"],changes["acceptance"]) if t)
    return dict(first_output_difference=diff,first_event_difference=changes,
                focus=[focus(i) for i in sorted(active)])


def audit(h,f):
    fixed24.configure()
    arms=comp.paired_setup(h,f)
    out={}
    receipts=(HERE/"tw24-a2-audit.json",HERE/"tw24-r2-audit.json")
    check(tuple(map(digest,receipts))==strict24.REFERENCE and
          digest(HERE/"tw24-compare.json")==strict24.COMPARISON,"evidence pins")
    for mode,path in zip(("A","R"),receipts):
        doc=json.loads(path.read_bytes())
        check(doc["reproduced"] and all(doc["gates"].values()) and
              arms[mode][0].binding==doc["prior_order"],"replay receipt")
    (a,u,*_),(r,v,*_)=(arms[k][1] for k in ("A","R"))
    for key in WANTED:
        i=prev.KEYS.index(key)
        l,m=(d["records"][key] for d in (u,v))
        check(l["prompt"]==m["prompt"],"request identity")
        row=through(a["events"][i],r["events"][i],a["rows"][i]["ids"],r["rows"][i]["ids"])
        out[key]=dict(row,same_first_logits=l["logits"]==m["logits"],
                      same_first_hidden=l["hidden"]==m["hidden"])
    return dict(events=out,comparison=strict24.COMPARISON,receipt_sha256=strict24.REFERENCE,
                identity="two native orders",formal=False,causal=False,
                scripts={k:digest(HERE/k) for k in ("timeline24.py","prefix22.py","strict24.py")})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("helpers","frozen"):
        cli.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve(strict=True))
    args=cli.parse_args()
    print(json.dumps(audit(args.helpers,args.frozen),sort_keys=True,allow_nan=False))
