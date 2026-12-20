"""First-layer BA holdout. Test every affected span, never select by its value.

The initial four prompts are a development set. The other 28 have known
schedule metadata but their BA results were not part of the rule design.
Only a schedule, the frozen prompts and the real weights reach the workers.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import anchor25
import manifest24
import row25
from row25 import slot,base,strict24,digest,check,private

HERE=Path(__file__).resolve().parent
DEV=frozenset(("request-15","request-25","request-28","request-30"))
PIN="4428838e900ca0d0ff955fd9bf2e41d4bca9811a7794fa9a99f836b91526c0ef"
NAMES=("one","two")
SIDES=("A","R")


def decide(history):
    """Run online per prompt per arm. 'two' waits for a repeated width."""
    out={}
    prev=None
    confirmed=False
    last=None
    cursor=0
    for start,q,_,d,m,_ in history:
        check(start==cursor and 0<q and 0<=d and d+q<=m,"history")
        cursor+=q
        x=anchor25.advance(q,d,m,prev)
        # Bind the second candidate to its own causal anchor. A fall before
        # confirmation does not inherit the original, unconfirmed height.
        if x["anchor"] is None:
            last=None
            confirmed=False
        elif prev is None or last is None or d>prev["d"] or last-d>2:
            last=d
            confirmed=False
        elif not confirmed:
            confirmed=(last==d)
            last=d
        if q==7168:
            out[start]=dict(d=d,m=m,one=x["gap"],two=0 if last is None else last-d)
        prev=x
    check(cursor==65536,"incomplete prompt")
    return out


def selection(orders):
    cuts=set().union(*(set(x) for x in orders.values()))
    return [(start,{s:v[start] for s,v in orders.items() if start in v})
            for start in sorted(cuts)
            if any(v[start][a] for v in orders.values() if start in v for a in NAMES)]


def plan(h,f):
    cfg=base.load_plan(HERE/"row25-plan.json",PIN)
    check(f==anchor25.FROZEN and h==anchor25.HELPERS and digest(f)==base.FROZEN,"paths")
    base.fixed24.configure()
    arms=base.comp.paired_setup(h,f)
    check(list(arms)==list(SIDES) and [a[0].binding for a in arms.values()]==cfg["preceding_owners"],
          "preceding owner mismatch")
    rows=[]
    history={}
    for i,key in enumerate(base.comp.st.prev.KEYS[2:],2):
        orders={}
        for label,(ctx,obs,*_) in arms.items():
            rec=obs[1]["records"][key]
            check(base.comp.st.nat.tw_wave.content(ctx.prompts[i])==rec["prompt"],"request")
            history[key,label]=rec["history"]
            orders[label]=decide(rec["history"])
        for start,views in selection(orders):
            rows.append(dict(key=key,index=i,start=start,sides=views))
    check(len(history)==64 and rows,"selection")
    cfg.update(rows=rows,arms=list(NAMES),dev=sorted(DEV),service_hashes_for_dev_only=True,
               selection="all changed and matching 7168 spans",history=base.identity(
                   [[k,s,v] for (k,s),v in history.items()]))
    for key in ("probe","heights","common","sentinel"):
        cfg.pop(key,None)
    cfg["sources"].update({x:digest(HERE/x) for x in (
        "anchor25.py","gate25.py","hold25.py","hold25_owner.sh","manifest24.py")})
    return dict(cfg,pin=base.identity(cfg))


def segment(t,m,ids,row):
    start=row["start"]
    seq=ids[start:start+7168]
    reps={}
    branches={}
    norm_pin=None
    for label,info in row["sides"].items():
        d,total=info["d"],info["m"]
        z=m.project(seq,offset=d,total=total)
        norm=z["norm_in"].contiguous()
        orig=z["ba"].contiguous()
        bind=base.snap(t,norm)
        check(norm_pin in (None,bind),"input normalization drift")
        norm_pin=bind
        sha=base.snap(t,orig)
        del z
        def at(gap):
            if gap==0:
                return orig
            check(0<gap<=2 and d+7168==total,"padding")
            x=norm.new_zeros((gap+total,5120))
            x[d+gap:].copy_(norm)
            return m.gemm(x,m.weights["ba"],None)[d+gap:].contiguous()
        reps[label]={"native":orig}
        checks={}
        for k in NAMES:
            got=at(info[k])
            reps[label][k]=got
            checks[k]=dict(sha=base.snap(t,got),delta=base.difference(t,orig,got))
        branches[label]=dict(native=sha,checks=checks)
    paired={}
    if len(reps)==2:
        for k in ("native",*NAMES):
            paired[k]=base.difference(t,reps["A"][k],reps["R"][k])
    return dict(row=row,arms=branches,norm=norm_pin,paired=paired)


def audit(opt):
    cfg=base.load_plan(opt.plan,opt.pin)
    check(plan(anchor25.HELPERS,anchor25.FROZEN)["pin"]==opt.pin,"selection drift")
    strict24.q64_audit.closed(opt.out.parent)
    files=manifest24.inventory(opt.out.parent,opt.receipt)
    paths={opt.out/f"rank-{i}.jsonl" for i in range(4)}
    check(opt.out.name=="results" and set(opt.out.iterdir())==paths and paths<=files,"rank files")
    references=[HERE/f"tw24-{k}-audit.json" for k in ("a2","r2")]
    check(tuple(map(digest,references))==strict24.REFERENCE,"service references")
    docs=[json.loads(path.read_bytes()) for path in references]
    summary={p:{a:Counter() for a in NAMES} for p in ("dev","held")}
    workers=set()
    changes=[]
    for rank in range(4):
        traces=strict24.traces(docs,rank)
        head,*records=map(json.loads,(opt.out/f"rank-{rank}.jsonl").read_bytes().splitlines())
        model=head["model"]
        workers.add(head["worker"])
        check(head["rank"]==model["rank"]==rank and head["physical"]==rank+2 and
              model["index"]==slot.emb.INDEX and model["weight_sha256"]==cfg["rank_weights"][rank] and
              model["gemm"]=="torch.nn.functional.linear" and head["pin"]==opt.pin and
              [r["row"] for r in records]==cfg["rows"],"worker coverage")
        for record in records:
            r=record["row"]
            key,start=r["key"],r["start"]
            group="dev" if key in DEV else "held"
            arms=record["arms"]
            check(set(arms)==set(r["sides"]) and strict24.valid(record["norm"]),"sides")
            for s,z in arms.items():
                check(strict24.valid(z["native"]) and set(z["checks"])==set(NAMES),"bindings")
                if key in DEV:
                    ref=traces[s][key,start]["data"]
                    check(z["native"]==ref["ba"]["sha"] and record["norm"]==ref["norm_in"]["sha"],
                          "dev endpoint")
                for name,result in z["checks"].items():
                    c=summary[group][name]
                    gap=r["sides"][s][name]
                    count=result["delta"]["values"]
                    check(0<=count<=7168*24 and (count==0)==(result["sha"]==z["native"])
                          and strict24.valid(result["sha"]) and (gap or not count),"native delta")
                    c.update(selected_sides=1,moved_sides=int(gap!=0),changed_sides=int(count!=0),
                             changed_values=count)
                    if count:
                        changes.append([name,key,start,rank,s,count])
            pairs=record["paired"]
            if len(arms)==1:
                check(not pairs,"missing peer")
                continue
            check(set(pairs)=={"native",*NAMES},"peer coverage")
            for name in NAMES:
                a,b=(arms[s]["checks"][name]["sha"] for s in SIDES)
                x,y=(arms[s]["native"] for s in SIDES)
                check((x==y)==(pairs["native"]["values"]==0) and
                      (a==b)==(pairs[name]["values"]==0),"peer delta")
                summary[group][name].update(pairs=1,stable_before=int(x==y),stable_after=int(a==b),
                     fixed=int(a==b and x!=y),broken=int(x==y and a!=b),
                     changed_equal_control=int(x==y and (x!=a or y!=b)))
    check(len(workers)==4,"workers")
    return dict(pin=opt.pin,receipt=opt.receipt,owner=opt.out.parent.name,summary=summary,
                history=cfg["history"],changed=changes,selected_prompts=len(set(r["key"] for r in cfg["rows"])),
                selected_spans=len(cfg["rows"]),formal=False,numerical_gate_passed=False,
                limitations=["First-layer BA only","Development prompts alone have service BA digests",
                             "Paired contrast only where the corresponding full span exists"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","check","audit"))
    for name in ("helpers","plan","frozen","out"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True))
    cli.add_argument("--pin")
    cli.add_argument("--receipt")
    opt=cli.parse_args()
    if opt.action=="run":
        private(slot.run,segment=segment)(opt)
    elif opt.action=="check":
        base.load_plan(opt.plan,opt.pin)
    else:
        doc=plan(opt.helpers,opt.frozen) if opt.action=="plan" else audit(opt)
        print(json.dumps(doc,sort_keys=True,allow_nan=False))
