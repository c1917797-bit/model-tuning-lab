"""Native BA row-order interventions on the two frozen Q64 geometries.

The diagnostic never selects an implementation from target output values.
All algorithms use metadata only. Alternate rows are zero controls. A second
control fills the frame prefix with normalized rows for a nonzero sentinel
test. It does not imply real decode coverage. No raw activations are written.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import slot24 as slot
import scalar25
from slot24 import base,strict24,digest,check
from state24 import private

HERE=Path(__file__).resolve().parent
SOURCES=("row25.py","row25_owner.sh","scalar25.py","manifest24.py")
TARGET=("request-28",49280)
POSITION=51949
COLUMN=14
HEIGHTS=(7168,7184,7186,7187,7188,7190,7192,7200,7232,7296,8064)
RULES=("native","ceil4","roll4","ceil16","roll16","to64")


def plan():
    slotpath=HERE/"slot24-plan.json"
    cfg=base.load_plan(slotpath,"bed7de4e89c45b7dca49a1310d1d49a334190d8663ba29118b5a15c443b956eb")
    cfg.update(arms=list(RULES),parent_slot=digest(slotpath),sentinel="logical prefill controls",
               probe=[*TARGET,POSITION,COLUMN],heights=list(HEIGHTS),
               common="q=7168 and trailing offset <=64. No dependence on probe outcomes.",
               reject="any mismatch against a corresponding original forbids deployment")
    cfg["sources"].update({k:digest(HERE/k) for k in SOURCES})
    return dict(cfg,pin=base.identity(cfg))


def policy(mode,d,m,n):
    check(mode in RULES and 0<=d and d+n<=m<=8064,"extent")
    if n!=7168 or n+d!=m or d>64 or mode=="native":
        return d,m,0
    if mode=="to64":
        return 64,n+64,0
    grid=16 if mode.endswith("16") else 4
    shift=(-d)%grid
    if mode.startswith("roll"):
        return d,m,shift
    return d+shift,m+shift,0


def runs(values):
    out=[]
    for i,x in enumerate(values):
        if not out or x!=out[-1][2]:
            out.append([i,i+1,x])
        else:
            out[-1][1]+=1
    return out


def sweep(t,m,vector,values):
    w=m.weights["ba"]
    out={}
    for height in HEIGHTS:
        frame=vector.expand(height,-1).contiguous()
        def evaluate():
            output=m.gemm(frame,w,None)[:,COLUMN].contiguous().cpu()
            check(output.dtype==t.bfloat16 and bool(t.isfinite(output).all()),"sweep ABI")
            return output.view(t.int16).tolist()
        xs=evaluate()
        check(xs==evaluate(),"unstable same input")
        intervals=runs(xs)
        out[height]=dict(distinct=len(set(xs)),count=len(intervals),intervals=intervals[:128],
                         neighborhood=xs[2684:2693],complete=len(intervals)<=128)
    for k,h,i in (("A",7188,2689),("R",7186,2687),("R_at_A_width",7188,2687)):
        check(int(values[k].detach().cpu().contiguous().view(t.int16).item())==
              out[h]["neighborhood"][i-2684],"broadcast contrast "+k)
    return dict(order=scalar25.analyze(vector,w[COLUMN],values),sweep=out)


def segment(t,m,ids,row):
    start,n=row["start"],row["q"]
    special=(row["key"],start)==TARGET and m.rank==1
    data={}
    values={}
    for label,(d,total) in zip(("A","R"),row["loc"]):
        z=m.project(ids[start:start+n],offset=d,total=total)
        norm=z["norm_in"].contiguous()
        original=z["ba"].contiguous()
        ref={k:base.snap(t,z[k]) for k in base.INPUTS}
        del z
        if special:
            values[label]=original[POSITION-start,COLUMN].reshape(1).clone()
        cache={}
        prefix=min(d,n)
        for rule in RULES:
            dest,height,shift=geo=policy(rule,d,total,n)
            if geo in cache:
                continue
            frame=norm.new_zeros((height,5120))
            active=frame[dest:dest+n]
            if shift:
                active[shift:].copy_(norm[:-shift])
                active[:shift].copy_(norm[-shift:])
            else:
                active.copy_(norm)
            probe=m.gemm(frame,m.weights["ba"],None)
            ba=probe[dest:dest+n]
            if shift:
                ba=t.cat((ba[shift:],ba[:shift]),dim=0)
            sha=base.snap(t,ba)
            if rule=="native":
                check(sha==ref["ba"],"repeatability")
            item=dict(sha=sha,delta=base.difference(t,original,ba),sentinel=None)
            if prefix and n==7168 and total==d+n and d<=64:
                frame[:prefix].copy_(norm[-prefix:])
                control=m.gemm(frame,m.weights["ba"],None)
                logical=control[dest:dest+n]
                if shift:
                    logical=t.cat((logical[shift:],logical[:shift]),dim=0)
                check(base.snap(t,logical)==sha,"prefix-dependent result")
                item["sentinel"]=base.snap(t,control[:prefix])
                del control,logical
            cache[geo]=item
            if special:
                values[label+"_"+rule]=ba[POSITION-start,COLUMN].reshape(1).clone()
            del frame,active,probe,ba
        data[label]=dict(ref=ref,checks={k:cache[policy(k,d,total,n)] for k in RULES})
    entry=dict(row=row,arms=data)
    if special:
        for i in (16,17,18,19,20):
            x=norm.new_zeros((7188,5120))
            x[i:i+n].copy_(norm)
            projected=m.gemm(x,m.weights["ba"],None)
            key="R_at_A_width" if i==18 else "offset_"+str(i)
            values[key]=projected[i+POSITION-start,COLUMN].reshape(1).clone()
        entry["scalar"]=sweep(t,m,norm[POSITION-start],values)
    return entry



def audit(opt):
    cfg=base.load_plan(opt.plan,opt.pin)
    strict24.q64_audit.closed(opt.out.parent)
    paths=(HERE/"tw24-a2-audit.json",HERE/"tw24-r2-audit.json")
    cmpfile=HERE/"tw24-compare.json"
    check(tuple(digest(path) for path in paths)==strict24.REFERENCE and
          digest(cmpfile)==strict24.COMPARISON,"A/R binding")
    docs=[json.loads(path.read_bytes()) for path in paths]
    cmp=json.loads(cmpfile.read_bytes())
    check(cmp["reproduced_both"] and all(all(d["gates"].values()) for d in docs) and
          [d["prior_order"] for d in docs]==cfg["preceding_owners"],"service results")
    from manifest24 import inventory
    files=inventory(opt.out.parent,opt.receipt)
    check(opt.out.name=="results" and set(opt.out.iterdir())==
          {opt.out/f"rank-{i}.jsonl" for i in range(4)} and set(opt.out.iterdir())<=files,
          "rank files")
    summary={k:Counter() for k in RULES}
    target={}
    scalar=None
    rows=[]
    workers=set()
    sha={}
    for rank in range(4):
        traces=strict24.traces(docs,rank)
        file=opt.out/f"rank-{rank}.jsonl"
        sha[file.name]=digest(file)
        head,*records=map(json.loads,file.read_bytes().splitlines())
        model=head["model"]
        workers.add(head["worker"])
        check(head["rank"]==model["rank"]==rank and head["physical"]==rank+2 and
              model["index"]==slot.emb.INDEX and model["weight_sha256"]==cfg["rank_weights"][rank] and
              model["gemm"]=="torch.nn.functional.linear" and head["pin"]==opt.pin and
              [r["row"] for r in records]==cfg["rows"],"projection worker")
        for record in records:
            r=record["row"]
            key,start=r["key"],r["start"]
            ends={}
            for i,side in enumerate(base.LABELS):
                path=cmp["requests"][key]["ranks"][rank]["paths"][i]
                loc=next(x for x in path if x["start"]==start)
                ends[side]=dict(traces[side][key,start],total=loc["total"])
                check(ends[side]["offset"]==loc["offset"] and ends[side]["q"]==loc["q"],"trace")
            l,rside=(record["arms"][k] for k in ("A","R"))
            check(l["ref"]["norm_in"]==rside["ref"]["norm_in"],"norm change")
            for side,arm in record["arms"].items():
                check(set(arm["checks"])==set(RULES) and set(arm["ref"])==set(base.INPUTS),"fields")
                check(all(v==ends[side]["data"][k]["sha"] for k,v in arm["ref"].items()),
                      "service mismatch")
            ref=[a["ref"]["ba"] for a in (l,rside)]
            if (key,start)==TARGET and rank==1:
                scalar=record["scalar"]
            results={}
            for mode in RULES:
                ab=[a["checks"][mode] for a in (l,rside)]
                x,y=[z["sha"] for z in ab]
                check(all((p["delta"]["values"]==0)==(p["sha"]==v) for p,v in zip(ab,ref)),
                      "inconsistent changes")
                changed=any(policy(mode,j,k,r["q"])!=(j,k,0) for j,k in r["loc"])
                sentinel=[a["checks"]["native"]["sentinel"] for a in (l,rside)]
                entry=dict(stable=x==y,match_A=x==ref[0],match_R=y==ref[1],touched=changed,
                           matches_both=[x,y]==ref,converged_A=x==y==ref[0],
                           converged_R=x==y==ref[1],original_same=ref[0]==ref[1],
                           changed_control=ref[0]==ref[1] and [x,y]!=ref,
                           prefix_tested=any(sentinel),
                           prefix_drift=[z["sentinel"] for z in ab]!=sentinel)
                summary[mode].update({k:int(v) for k,v in entry.items()})
                results[mode]=dict(entry,deltas=[z["delta"] for z in ab])
            if (key,start)==TARGET:
                target[rank]=results
            rows.append(dict(rank=rank,key=key,start=start,results=results))
    check(len(workers)==4 and len(rows)==176 and len(target)==4 and scalar is not None
          and summary["native"]["matches_both"]==176,"coverage")
    return dict(rows=rows,summary=summary,workers=sha,pin=opt.pin,service=strict24.REFERENCE,
                owner=opt.out.parent.name,formal=False,numerical_gate_passed=False,
                scalar=scalar,target=target,receipt=opt.receipt,
                interpretation="Changing endpoint values is a diagnostic only, never automatic acceptance.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","check","run","audit"))
    for name in ("plan","frozen","out"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True))
    cli.add_argument("--pin")
    cli.add_argument("--receipt")
    opt=cli.parse_args()
    if opt.action=="run":
        private(slot.run,segment=segment)(opt)
    elif opt.action=="check":
        base.load_plan(opt.plan,opt.pin)
    else:
        d=plan() if opt.action=="plan" else audit(opt)
        print(json.dumps(d,sort_keys=True,allow_nan=False))
