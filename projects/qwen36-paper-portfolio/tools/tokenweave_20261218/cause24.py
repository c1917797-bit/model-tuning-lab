"""First-layer placement intervention. Four local TP shards, no shared model cache.

Restore each segment from the frozen prompt and real model. Compare a rank's
recomputed activations to service digests before interpreting a changed BA.
Never use a generated value as input. Other physical rows are zero controls.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from hashlib import sha256
import embed24 as emb
import conv24
from state24 import digest,check,WANTED
import compare24 as comp
import fixed24
import tw_capture

HERE=Path(__file__).resolve().parent
FROZEN="ac61bd44c17e9420c642ed16891edf8714b2184bc4db9a623c48cbf79b0e9ea6"
LABELS=("A","R")
INPUTS=("norm_in","qkv","z","b","a","ba")
DOWN=("q","k","v","g","beta","conv_out_state")


def identity(d):
    return sha256(json.dumps(d,sort_keys=True,allow_nan=False).encode()).hexdigest()


def plan(h,f):
    fixed24.configure()
    arms=comp.paired_setup(h,f)
    check(digest(f)==FROZEN,"frozen input")
    rows=[]
    for key in WANTED:
        locs=[comp.geometry(arms[k][1],key) for k in LABELS]
        i=comp.st.prev.KEYS.index(key)
        check(list(locs[0])==list(locs[1]),"segment mismatch")
        for arm in arms.values():
            check(comp.st.nat.tw_wave.content(arm[0].prompts[i])==arm[1][1]["records"][key]["prompt"],
                  "bad prompt binding")
        for start,row in locs[0].items():
            check(row["q"]==locs[1][start]["q"],"width drift")
            rows.append(dict(key=key,index=i,start=start,q=row["q"],
                             loc=[[a[start]["offset"],a[start]["total"]] for a in locs]))
    sources=dict(comp.PINS)
    for k in ("cause24.py","cause24_owner.sh","embed24.py","conv24.py","tw_capture.py"):
        sources[k]=digest(HERE/k)
    cfg=dict(frozen=FROZEN,sources=sources,rows=rows,weights=conv24.manifest(),
             preceding_owners=[arm[0].binding for arm in arms.values()],
             other_rows="zero",embedding="selected rows without HCCL",formal=False)
    return dict(cfg,pin=identity(cfg))


def load_plan(path,pin):
    cfg=json.loads(path.read_bytes())
    check(cfg.pop("pin")==pin==identity(cfg),"plan pin")
    for k,v in cfg["sources"].items():
        check(digest(HERE/k)==v,"source drift "+k)
    return cfg


def snap(t,x):
    return emb.snapshot(t,x)["sha"]


def difference(t,x,y):
    # Raw int16 view preserves signed zero.
    a,b=(z.detach().cpu().contiguous().view(t.int16) for z in (x,y))
    mask=a!=b
    n=int(mask.sum())
    if not n:
        return dict(values=0)
    first=mask.nonzero()[0].tolist()
    return dict(values=n,rows=int(mask.any(dim=1).sum()),first=first)


def interventions(loc):
    (oa,ta),(ob,tb)=loc
    span=max(ta,tb)
    return dict(A=(oa,ta),R=(ob,tb),posA=(oa,span),posR=(ob,span),
                widthA=(0,ta),widthR=(0,tb),solo=(0,None))


def probe(t,m,weights,row,prompt,previous):
    start,n=row["start"],row["q"]
    seq=prompt[start:start+n]
    candidate={}
    x=None
    for side,(offset,total) in zip(LABELS,row["loc"]):
        arm=m.project(seq,offset=offset,total=total)
        candidate[side]={k:snap(t,arm[k]) for k in INPUTS}
        if side=="A":
            x=arm
    check(x is not None,"missing control")
    conv=conv24.replay(*(x[k].contiguous() for k in ("qkv","b","a")),previous,weights)
    for k,v in conv.items():
        candidate["A"][k]=snap(t,v if k=="conv_out_state" else v[0])
    # Cross physical placement, hold all of the logical post-RMSNorm data
    # identical and verify the same placement against the separate GEMM above.
    norm=x["norm_in"].contiguous()
    guesses={}
    values={}
    for name,(offset,total) in interventions(row["loc"]).items():
        total=total or n
        if (offset,total) not in guesses:
            y=norm.new_zeros((total,5120))
            y[offset:offset+n].copy_(norm)
            guess=m.gemm(y,m.weights["ba"],None)[offset:offset+n]
            guesses[offset,total]=guess
        values[name]=guesses[offset,total]
    observed={k:snap(t,v) for k,v in values.items()}
    changed={k:difference(t,values[a],values[b]) for k,a,b in (
        ("observed","A","R"),("offset_only","posA","posR"),("width_only","widthA","widthR"),
        ("solo_vs_A","solo","A"),("solo_vs_R","solo","R"))}
    return dict(row=row,project=candidate,ba=observed,changes=changed),conv["conv_out_state"]


def run(plan_path,pin,f,out):
    cfg=load_plan(plan_path,pin)
    check(digest(f)==cfg["frozen"]==FROZEN,"input drift")
    d=json.loads(f.read_bytes())
    ids=d["warmup"]+d["requests"]
    rank=int(os.environ["LOCAL_RANK"])
    check(0<=rank<4 and os.environ["WORLD_SIZE"]=="4" and
          os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="0,1,2,3","rank")
    check(out.resolve()==Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve()/"results","owner")
    import torch
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    check(tw_capture.physical(rank)==rank+2,"mapping")
    enable_custom_op()
    with torch.inference_mode():
        actual=conv24.native_identity()
        w=conv24.load(rank,"npu:"+str(rank))
        m=emb.load_rank(rank,"npu:"+str(rank),gemm="linear")
        last={}
        path=out/f"rank-{rank}.jsonl"
        with path.open("x",buffering=1) as log:
            print(json.dumps(dict(pin=pin,rank=rank,physical=rank+2,worker=os.getpid(),
                             model=m.manifest,native=actual)),file=log)
            for row in cfg["rows"]:
                k=row["key"]
                event,last[k]=probe(torch,m,w,row,ids[row["index"]],last.get(k))
                print(json.dumps(event,sort_keys=True),file=log)


def observe(record,traces):
    row=record["row"]
    match={}
    same=True
    for k,events in zip(LABELS,traces):
        event=events[row["key"],row["start"]]
        check(event["q"]==row["q"] and event["offset"]==row["loc"][LABELS.index(k)][0],"placement")
        data=event["data"]
        out=record["project"][k]
        match[k]={name:out[name]==data[name]["sha"] for name in out if name in data}
        same=same and all(match[k].get(name,False) for name in ("qkv","b","a"))
        same=same and all(match[k].get(name,True) for name in ("norm_in","z","ba"))
    bits=record["ba"]
    x,y=record["project"]["A"],record["project"]["R"]
    same=same and x["norm_in"]==y["norm_in"] and x["ba"]==bits["A"] and y["ba"]==bits["R"]
    for field,a,b in (("observed","A","R"),("offset_only","posA","posR"),("width_only","widthA","widthR"),
                      ("solo_vs_A","solo","A"),("solo_vs_R","solo","R")):
        check((bits[a]!=bits[b])==(record["changes"][field]["values"]>0),"inconsistent byte difference")
    return dict(key=row["key"],start=row["start"],loc=row["loc"],matches=match,
                matched=bool(same),changes=record["changes"])


def audit(plan_path,pin,out,paths):
    cfg=load_plan(plan_path,pin)
    receipts=[json.loads(path.read_bytes()) for path in paths]
    check([r["prior_order"] for r in receipts]==cfg["preceding_owners"],"source layout")
    rows=[]
    summary=Counter()
    pins={}
    for rank in range(4):
        traces=[]
        for r in receipts:
            name=f"rank-{rank}.jsonl"
            f=HERE.parent.parent/r["owner"]/"Aobs"/"state24"/name
            check(digest(f)==r["state"]["traces"][name],"trace drift")
            traces.append({(v["key"],v["start"]):v for line in f.read_bytes().splitlines()[1:]
                           for v in json.loads(line)["rows"]})
        path=out/f"rank-{rank}.jsonl"
        pins[path.name]=digest(path)
        head,*records=map(json.loads,path.read_bytes().splitlines())
        check(head["rank"]==rank and head["physical"]==rank+2 and head["pin"]==pin and
              [r["row"] for r in records]==cfg["rows"],"record coverage")
        for record in records:
            detail=observe(record,traces)
            summary["segments"]+=1
            summary["matched"]+=int(detail["matched"])
            summary["conv_matches"]+=int(all(detail["matches"]["A"][k] for k in DOWN))
            if detail["matched"]:
                for k,v in detail["changes"].items():
                    summary[k]+=int(v["values"]>0)
            rows.append(dict(detail,rank=rank))
    return dict(rows=rows,summary=summary,pin=pin,worker_sha256=pins,
                reports=[digest(p) for p in paths],original_replays=all(r["reproduced"] for r in receipts),
                projection_only=True,zero_other_rows=True,formal=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","check","audit"))
    for name in ("plan","helpers","frozen","out","report","replay-report"):
        parser.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True))
    parser.add_argument("--pin")
    o=parser.parse_args()
    if o.action=="plan":
        print(json.dumps(plan(o.helpers,o.frozen),sort_keys=True,allow_nan=False))
    elif o.action=="check":
        load_plan(o.plan,o.pin)
    elif o.action=="run":
        run(o.plan,o.pin,o.frozen,o.out)
    else:
        print(json.dumps(audit(o.plan,o.pin,o.out,(o.report,o.replay_report)),sort_keys=True,allow_nan=False))
