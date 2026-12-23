"""S101. Link S97 and the guarded candidate to the five S91 runs.

Read-only, no NPU access. Fresh imports isolate each sealed service harness.
Report exact equality partitions only. No majority reference or timing credit.
"""
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile

import cross91 as old
from cross91 import need, read


def candidate(d, t, j, launch, guarded):
    home=d/j
    need(sha256(read(home/"launch.sha256")).hexdigest()==launch)
    for line in read(home/"launch.sha256").decode().splitlines():
        pin,name=line.split("  ")
        need(sha256(read(home/name)).hexdigest()==pin)
    sys.path.insert(0,str(home))
    for name in ("tap69","depth62","state62","observe97","state97","heads100","state100"):
        sys.modules.pop(name,None)
    import state97 as p
    if guarded:
        import state100 as h
    else:
        h=p
    need(p.HOME==p.p.HOME==home and p.s.ROOT==d/t.S60)
    ctx,plan,a,left=h.plan(d/"pressure02")
    need(p.encoded(plan)==read(home/"plan.json") and read(home/"audit-exit")==b"2\n")
    body=read(home/"audit.json")
    owner=d.parent/json.loads(body)["owner"]
    need(owner.parent==d.parent and read(owner/"exit_code")==b"0\n")
    captured=[]
    fn=p.p.first_by_layer
    def capture(x,y,l,r):
        need(not captured and l["summary"]["owner"]==t.A and
             r["summary"]["owner"]==y.arm["summary"]["owner"]==owner.name)
        captured.append((y,r))
        return fn(x,y,l,r)
    p.p.first_by_layer=capture
    try:
        result=h.audit(ctx,plan,a,left,owner)
    finally:
        p.p.first_by_layer=fn
    need(p.encoded(result)==body and result["formal"] is False)
    view,data=captured[0]
    maps=t.tables(owner/"Bobs",p.p.cache41,data)
    return t.side(view,data,maps,p.f.t.batches)


def code(values):
    keys=[]
    s=""
    for v in values:
        if v not in keys:
            keys.append(v)
        s+=chr(65+keys.index(v))
    return s


def compare(t, arms):
    order=list(old.ORDER)+["B97"]+(["H100"] if len(arms)==7 else [])
    need(len(order)==len(arms))
    n=849
    need(all(t.common(arms[0],x)==(n,None) for x in arms[1:]))
    early=[]
    totals=Counter()
    first={}
    at822={}
    touched=Counter()
    distinct=Counter()
    for i in range(n):
        for r in range(4):
            states=[x.ranks[r][i].states for x in arms]
            need(all(len(x)==128*32 for x in states))
            if len(set(states))==1:
                continue
            for j,(layer,kind) in enumerate(old.LAYERS):
                part=code([s[j*32:j*32+32] for s in states])
                if len(set(part))==1:
                    continue
                touched[i+1]+=1
                item=[i+1,layer,kind,r,part]
                if i<821:
                    early.append(item)
                if i==821:
                    distinct[part]+=1
                for a,label in enumerate(order[:-1]):
                    if part[a]==part[-1]:
                        continue
                    totals[label]+=1
                    if label not in first or item<first[label]:
                        first[label]=item
                    if i==821 and (label not in at822 or item<at822[label]):
                        at822[label]=item
    focus={}
    for pos in range(1,513):
        seen=[t.spot(s,pos) for s in arms]
        need(all(p==seen[0] for p in seen))
        for field in ("hidden","logits","top","choice"):
            part=code([x.focus[pos-1][field] for x in arms])
            if len(set(part))>1:
                focus.setdefault(field,{}).setdefault(part,[]).append(pos)
    return dict(order=order,compared_to=order[-1],steps=n,items_per_pair=n*128*4,
                different={k:totals[k] for k in order[:-1]},first=first,first822=at822,
                early=sorted(early)[:64],early_count=len(early),groups822=distinct,
                changed_steps=touched,request20=focus,formal=False,numerical_gate_passed=False,
                note="Codes identify equal writes within one item only. No cause or majority vote.")


def review(d,guarded):
    old.seals(d)
    t,arms=old.four(d)
    arms.append(old.fifth(d,t))
    prior=old.compare(t,arms)
    expect=read(d/"tw91-check.8aUWVrMl"/"report.json")
    need(sha256(expect).hexdigest()=="d518aeb52509e3cd871c77a42be4f05609f2a3bf45aad0f868538faf93a338f2")
    original=json.loads(expect)
    need(all(json.loads(old.encoded(prior))[k]==original[k] for k in prior))
    arms.append(candidate(d,t,"tw97-trace.NrxtMQtc",
                "46fede20298850622c3b55c62c4a66abf6b57534f95bfd6137a10d64504858d6",False))
    if guarded:
        arms.append(candidate(d,t,"tw100-head.6hbE8JKM",
                    "c2b8e34fec18ab687856b97296fed75ad7dc0b30fc57ea3652c8ad166059786c",True))
    old.seals(d)
    return compare(t,arms)


if __name__=="__main__":
    need(len(sys.argv)==3 and sys.argv[2] in ("six","seven"))
    with tempfile.TemporaryDirectory(prefix="tw101-") as tmp:
        root=Path(tmp).resolve(strict=True)
        tempfile.tempdir=str(root)
        sys.addaudithook(lambda event,args:old.read_only(event,args,root))
        with redirect_stdout(StringIO()):
            data=review(Path(sys.argv[1]).resolve(strict=True),sys.argv[2]=="seven")
        print(old.encoded(data).decode(),end="")
