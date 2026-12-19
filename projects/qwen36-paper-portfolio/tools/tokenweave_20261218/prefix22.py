"""Identify the first layout and MTP change when first logits matched.

Only compare events up to and including the first changed token. Steps are
one-based sampler steps. An eligible step is inferred, not proof of takeover.
"""
import argparse
import json
from pathlib import Path
import first22 as free
from q64_audit import check, digest, read


def frame_key(frame):
    return tuple((start,q,count) for _,start,q,count in frame)


def eligible(frame):
    p,c,d,g=free.obs.geometry(frame,65536)
    return bool(p and d and 7168<=c+g<=8064 and (c+g)%2==0 and max(z[2] for z in frame)>256)


def compare(x,y,pair):
    check(len(x)==len(y)==512 and (pair is None or 1<=pair<=512),"prefix")
    def first(fn):
        return next((i for i,(l,r) in enumerate(zip(x,y),1)
              if i<=(pair or 512) and fn(l,0)!=fn(r,1)),None)
    events=dict(placement=first(lambda e,_:(e.slot,e.offset,e.width,e.rows,e.start,e.length,e.mixed)),
                role=first(lambda e,_:e.role),draft=first(lambda e,_:e.draft),
                acceptance=first(lambda e,_:e.accepted))
    return events


def extract(a,b,u,v,prior):
    keys=free.obs.fc.KEYS
    bound=[{i for i,f in enumerate(r["layout"],1) if eligible(f)} for r in (a,b)]
    check([len(s) for s in bound]==[r["summary"]["eligible_steps"] for r in (a,b)],"eligibility")
    out={}
    for i,k in enumerate(keys[2:],2):
        l,r=u["records"][k],v["records"][k]
        same=l["logits"]==r["logits"]
        if not same and k not in prior["initial"]["first_mismatch_keys"]:
            continue
        x,y=a["events"][i],b["events"][i]
        diff=free.obs.fc.first_diff(a["rows"][i]["ids"],b["rows"][i]["ids"])
        check(diff==prior["full"]["differences"].get(k,{}).get("first_difference"),"first position")
        prefill=[]
        for arm,allowed,record in zip((a,b),bound,(l,r)):
            steps=[j for j,f in enumerate(arm["layout"],1) for key,t,_,_ in f
                   if key==record["prompt"] and t<65536]
            check(len(steps)==len(record["history"]),"prefill count")
            prefill.append(dict(steps=steps,eligible=sorted(allowed.intersection(steps))))
        frame=next((j for j,(left,right) in enumerate(zip(x,y),1) if j<=(diff or 512)
                    and frame_key(a["layout"][left.step-1])!=frame_key(b["layout"][right.step-1])),None)
        item=dict(same_logits=same,same_hidden=l["hidden"]==r["hidden"],first_difference=diff,
                  first_mixed_eligible=[min(t) for t in bound],prefill=prefill,
                  first_context_shape_difference=frame,changes=compare(x,y,diff))
        if diff:
            item["at_difference"]=[{k:w for k,w in e._asdict().items() if k!="draft"}
                                   for e in (x[diff-1],y[diff-1])]
            item["same_draft"]=x[diff-1].draft==y[diff-1].draft
            item["both_proposed"]=all(z[diff-1].draft is not None for z in (x,y))
        out[k]=item
    check(sum(v["same_logits"] for v in out.values())==prior["initial"]["counts"]["same_logits"],
          "matched coverage")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("helpers","frozen","a","b","report"):
        p.add_argument("--"+name,type=Path,required=True)
    opt=p.parse_args()
    ctx=free.setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True))
    a,u=free.inspect(ctx,opt.a.resolve(strict=True),"Aobs")
    b,v=free.inspect(ctx,opt.b.resolve(strict=True),"Bobs")
    prior=read(opt.report)
    check(prior["initial"]==json.loads(json.dumps(free.first.compare(u,v))) and
          prior["full"]==json.loads(json.dumps(free.obs.comparison(a,b,True))),"report drift")
    print(json.dumps(dict(diagnostic=True,formal=False,causal=False,observed_only=True,
                     prior=digest(opt.report),matches=extract(a,b,u,v,prior)),sort_keys=True))
