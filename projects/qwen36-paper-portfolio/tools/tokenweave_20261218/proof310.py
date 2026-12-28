"""Read-only, fail-closed join of S308 free answers and S262/S310 controls. No model or client."""
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import re
import sys



def need(x,reason):
    if not x:
        raise ValueError(reason)


def read(path,sha=None):
    raw=path.read_bytes()
    if sha:
        need(sha256(raw).hexdigest()==sha,"digest "+path.name)
    return json.loads(raw)


def answers(folder,request):
    need(read(folder/"REQUEST.json")==request,"different input")
    doc=read(folder/"RESPONSE.json")
    need(doc["model"]==request["model"] and not doc.get("error"),"response")
    values=[]
    for i,(prompt,row) in enumerate(zip(request["prompt"],doc["choices"],strict=True)):
        ids=row["token_ids"]
        need(type(row["index"]) is int and i==row["index"] and row["prompt_token_ids"]==prompt,"slot")
        need(isinstance(row["text"],str) and row["finish_reason"] in ("stop","length")
             and isinstance(ids,list) and 0<len(ids)<=request["max_tokens"]
             and all(type(t) is int and t>=0 for t in ids),"content")
        values.append((ids,row["text"],row["finish_reason"],row.get("stop_reason")))
    return values


def compare(first,a,b,d):
    delta={}
    for i,(left,right,test) in enumerate(zip(a,b,d,strict=True),first):
        need(right==test,"native control output differs at %d"%i)
        if left!=right:
            pos=next((p for p,(x,y) in enumerate(zip_longest(left[0],right[0]),1) if x!=y),None)
            need(pos is not None,"text or termination changed without token difference")
            delta[i]=pos
    return delta


def audit(l):
    from align192 import geometry
    summary=read(l/"tw308-complete.BaaIhrSG/all.json",
                 "bfc8ca86e38d1d023dba95c0fecd471d5357e96bcca0525a7ae1f12c4db50d65")
    control=read(l/"tw309-pair.oaKISkkI/check.json",
                 "6e0ab4c0384ac52ba001519ca1c6e01919dda3d514d1500da245e62e2c1f84a6")["services"]["D"]
    j=l/"tw310-native.9htHSujx"
    need(not (j/"failure.json").exists() and read(j/"terminal.json")==dict(lossless=False,formal=False)
         and read(j/"identity.json")==read(l/"tw310-claim.json"),"closure")
    old=l.parent/"continuation-48h-20261224T090302Z.xcQBvQAK"
    table={17:(l/"tw200-fill.Sf0MITCl",old,1),71:(old/"tw180-release.PXYluumt",old,11),
           122:(l/"tw195-resume.4gXHL2fW",l,3)}
    cases={x["index"]:x for x in summary["services"] if x["changed"] and x["profile"]==32}
    need(table.keys()==cases.keys() and len({x["owner"] for x in cases.values()})==3,"coverage")
    out=[]
    owners=set()
    for i,(source,origin,n) in table.items():
        rec=cases[i]
        if i==122:
            ctrl=read(l/"tw262-native.sb9ZtsYY/auditD.json",control["audit"])
            need(ctrl["owner"]==control["owner"] and control["geometry"]==[True]*3 and ctrl["exact"]==90
                 and ctrl["role"]=="D","D binding")
        else:
            ctrl=read(j/("audit32-%d.json"%i))
            need(ctrl["receipt"]==rec["audit"] and ctrl["reproduced"]==ctrl["changed"]==rec["changed"]
                 and ctrl["exact"]==ctrl["rows"]==32*n and ctrl["launch"]==read(j/"identity.json")["launch"],"coverage")
        need(ctrl["full_steps"] and ctrl["cache"]==632320 and ctrl["owner"] not in owners,"single service")
        owners.add(ctrl["owner"])
        part=source/("32/part-%03d"%i)
        a=origin/read(part/"A.score.json")["owner"]/"native"
        b=l/rec["owner"]/"candidate"
        d=l/ctrl["owner"]/"diagnostic"
        need(len({p.parent for p in (a,b,d)})==3,"different services")
        need(sha256((d.parent/"SHA256SUMS").read_bytes()).hexdigest()==ctrl["manifest"]
             and sha256((b.parent/"candidate.sha256").read_bytes()).hexdigest()==rec["manifest"],"owner manifest")
        plan=read(d/"ENTRY_PLAN.json")
        plugins=plan["plugin_env"]["VLLM_PLUGINS"].split(",")
        need("q38_weave" not in plugins and "q191_gate" in plugins and read(d.parent/"exit_code")==0,"control")
        for p in (b,d):
            log=(p/"server.stdout").read_text(errors="replace")
            need(set(re.findall(r"NPU KV cache size:\s+([0-9,]+) tokens",log))=={"632,320"},"cache")
        frames=geometry(d)
        need(len(frames)==n and geometry(b)[:n]==frames,"full visible prefix")
        changes={}
        rows=tokens=0
        for frame in frames:
            first=frame["first"]
            folder="batch-%05d"%first
            req=read(a/folder/"REQUEST.json")
            aa,bb,dd=[answers(p/folder,req) for p in (a,b,d)]
            block=compare(first,aa,bb,dd)
            need(not changes.keys() & block.keys(),"repeated change")
            changes.update(block)
            rows+=len(dd)
            tokens+=sum(len(t[0]) for t in dd)
        need(sorted(changes)==sorted(rec["changed"]) and rows=={17:32,122:90,71:352}[i],"exact set")
        out.append(dict(shard=i,profile=32,original=a.parent.name,candidate=b.parent.name,
                        diagnostic=d.parent.name,control_cache=632320,packets=n,rows=rows,tokens=tokens,
                        first_difference_one_based=changes,full_visible_prefix=True))
    hist=Counter(v for o in out for v in o["first_difference_one_based"].values())
    need(sum(hist.values())==summary["profiles"]["32"]["count"]-summary["profiles"]["32"]["same"]==63,"count")
    return dict(records=out,rows=sum(x["rows"] for x in out),tokens=sum(x["tokens"] for x in out),
                reproduced=sum(hist.values()),first_tokens=hist[1],second_tokens=hist[2],diagnostic_only=True,
                formal=False,lossless=False,accepted=False)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),sort_keys=True))
