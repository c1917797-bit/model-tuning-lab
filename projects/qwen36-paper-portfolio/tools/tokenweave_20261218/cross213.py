"""Cross-profile wire comparison for the preregistered S212 free admission trials."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
from align192 import geometry
from loss208 import first_diff
from matrix211 import FINAL
from q64_audit import check, digest, read
from review200 import OLD
from review209 import HOMES
from read170 import manifest

ORDER=((32,122),(32,14),(32,71),(32,116),(64,116))
TRIAL="tw212-burst.DpDhqtQl"
KEY="aef732cf3bd713b026f9881df9c96e935e6a23260b99292e74474e84209bd25e"


def source(l,i):
    check(i in {index for _,index in ORDER},"unregistered shard")
    if i==14:
        return l/"tw200-fill.Sf0MITCl"
    if i==71:
        return l.parent/OLD/"tw180-release.PXYluumt"
    return l/"tw195-resume.4gXHL2fW"


def rows(root):
    frames=geometry(root)
    table={}
    for frame in frames:
        start=frame["first"]
        path=root/f"batch-{start:05d}"
        http=read(path/"HTTP.json")
        check(digest(path/"REQUEST.json")==http["request"]==frame["request"] and
              digest(path/"RESPONSE.json")==http["response"],"wire hashes")
        choices=read(path/"RESPONSE.json")["choices"]
        check(len(choices)==len(read(path/"REQUEST.json")["prompt"]),"incomplete batch")
        for idx,c in enumerate(choices):
            j=start+idx
            ids=c["token_ids"]
            check(c["index"]==idx and j not in table and ids and
                  c["finish_reason"] in ("stop","length"),"index or finish")
            table[j]=(ids,c["finish_reason"])
    return frames,table


def diff(x,y):
    check(x.keys()==y.keys() and x,"coverage")
    changed=[]
    for j in x:
        if x[j][0]!=y[j][0]:
            changed.append(j)
        else:
            check(x[j][1]==y[j][1],"finish")
    return set(changed)


def deltas(a,b,d):
    old=diff(a,b)
    now=diff(a,d)
    return dict(recovered=sorted(old-now),introduced=sorted(now-old),unresolved=sorted(old&now))


def inspect(l,v,n):
    t=l/TRIAL
    ref=v/"review-mmlu.json"
    check(0<n<=len(ORDER) and digest(t/"launch.sha256")==KEY and digest(ref)==FINAL,"sources")
    if n==len(ORDER):
        check(read(t/"terminal.json")==dict(formal=False,lossless=False) and
              not (t/"failure.json").exists(),"closure")
    review=read(ref)["profiles"]
    old=l.parent/OLD
    run=l.parent/"continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
    out=[]
    for k,i in ORDER[:n]:
        path=t/f"audit{k}-{i}.json"
        before=digest(path)
        raw=sp.check_output([sys.executable,"-B",str(t/"trial212.py"),"audit",KEY,str(k),str(i)],
                            cwd=run/HOMES[k],timeout=300)
        check(raw==path.read_bytes() and before==digest(path),"recheck")
        audit=json.loads(raw)
        df,d=rows(l/audit["owner"]/"candidate")
        frames={}
        arms={}
        for p in (k,96-k):
            index=review[str(p)]
            parent=source(l,i)
            part=parent/str(p)/f"part-{i:03d}"
            pin=index["receipts"][index["indices"].index(i)]
            check(manifest(part,[read(part/f"{a}.score.json")["owner"] for a in "AB"])==pin,"prior version")
            for a in "AB":
                label=f"{p}{a}"
                score=read(part/f"{a}.score.json")
                home=old if i==71 or (i==14 and a=="A") else l
                loc=home/score["owner"]/("native" if a=="A" else "candidate")
                f,r=rows(loc)
                check([(x["first"],x["request"]) for x in df]==[(x["first"],x["request"]) for x in f],"inputs")
                check(len(r)==len(score["scored"]),"wire count")
                for (j,(ids,finish)),s in zip(r.items(),score["scored"],strict=True):
                    h=sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
                    check(j==s["ordinal"] and h==s["ids"] and finish==s["finish"],"prior IDs")
                frames[label]=f
                arms[label]=r
        a,b=arms[f"{k}A"],arms[f"{k}B"]
        change=deltas(a,b,d)
        check(all(len(x)==audit[key] for key,x in change.items()),"change counts")
        for r,m in zip((a,b),audit["versus_AB"],strict=True):
            check(sorted(diff(r,d))==m["different"] and m["exact"]==len(r)-len(m["different"]),"audit")
        loss=audit["versus_AB"][0]["frozen_lost"]
        cases=[]
        for j in loss:
            ix=max(h for h,f in enumerate(df) if f["first"]<=j)
            data={**arms,"trial":d}
            cases.append(dict(ordinal=j,first=first_diff(a[j][0],d[j][0]),packet=df[ix]["first"],
                           sizes={s:len(r[j][0]) for s,r in data.items()},
                           stops={s:r[j][1] for s,r in data.items()},
                           matches=[s for s,r in arms.items() if r[j]==d[j]],
                           prefill={s:[item[0] for item in f[ix]["prefill"]] for s,f in {**frames,"trial":df}.items()}))
        out.append(dict(profile=k,index=i,receipt=before,count=len(d),cases=cases,**change,
                        exact={s:len(r)-len(diff(r,d)) for s,r in arms.items()},
                        full_steps=[s for s,f in frames.items() if f==df],
                        target_matches=audit["targets_exact"],attempts=audit["attempts"],added=audit["added"]))
    return dict(rows=out,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),sort_keys=True))
