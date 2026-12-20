"""SamePath-inspired shape controls for BA and QKVZ. No service modifications.

Natural offsets and lengths are run with the exact service prompt segment.
Only other rows are zero. A fixed height is a diagnostic dispatch control,
not a promise about the order CANN uses within a dot product. No output IDs
or service tensors are loaded in a device worker.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import cause24 as base
import embed24 as emb
import strict24
from state24 import digest,check

HERE=Path(__file__).resolve().parent
LIMIT=8064
TARGET=("request-15",65408)
SOURCES=("slot24.py","slot24_owner.sh","strict24.py")
FIELDS=("ba","qkv","z")
BASE_PIN="7d20e01a67171997b9e4fa9c450abb5adbcb087ee4189a09590e56d6f38a8d47"


def variants(total):
    check(type(total) is int and 0<total<=LIMIT,"height")
    rounded=(total+127)//128*128
    return dict(native=total,aligned=rounded,floor2048=max(2048,rounded),fixed=LIMIT)


def plan():
    parent=HERE/"retry24-plan.json"
    cfg=base.load_plan(parent,BASE_PIN)
    sources={**cfg["sources"],**{k:digest(HERE/k) for k in SOURCES}}
    info=emb._ranges(emb.MODEL)
    cfg.update(sources=sources,parent=digest(parent),arms=list(variants(1)),
               rank_weights=[strict24.weight_hashes(info,i) for i in range(4)],
               compare=list(strict24.REFERENCE),standalone_projection=True,cap=LIMIT,
               qkvz_extra=list(TARGET),offset_control="same M, all zero except target",
               original_oracle="hashes, never fed to worker")
    return dict(cfg,pin=base.identity(cfg))


def fingerprint(t,m,x,offset,rows,wide):
    y=m.gemm(x,m.weights["ba"],None)[offset:offset+rows]
    result=dict(ba=y.contiguous())
    if wide:
        z=m.gemm(x,m.weights["qkvz"],None)[offset:offset+rows]
        result.update(qkv=z[:,:2560],z=z[:,2560:])
    return result


def segment(t,m,ids,row):
    start,n=row["start"],row["q"]
    seq=ids[start:start+n]
    check(len(seq)==n,"segment length")
    wide=(row["key"],start)==TARGET
    results={}
    refs={}
    for name,(offset,total) in zip(base.LABELS,row["loc"]):
        ref=m.project(seq,offset=offset,total=total)
        refs[name]={k:base.snap(t,ref[k]) for k in base.INPUTS}
        results[name]={}
        norm=ref["norm_in"].contiguous()
        # Separate calls for each placement, even when the height or offset is identical.
        for policy,height in variants(total).items():
            x=norm.new_zeros((height,emb.HIDDEN))
            x[offset:offset+n].copy_(norm)
            projection=fingerprint(t,m,x,offset,n,wide)
            results[name][policy]={k:base.snap(t,v) for k,v in projection.items()}
            del projection,x
        check(all(refs[name][k]==v for k,v in results[name]["native"].items()),"repeat drift")
        del ref
    return dict(row=row,refs=refs,probe=results)


def run(opt):
    cfg=base.load_plan(opt.plan,opt.pin)
    check(digest(opt.frozen)==cfg["frozen"]==base.FROZEN,"frozen source drift")
    d=json.loads(opt.frozen.read_bytes())
    ids=d["warmup"]+d["requests"]
    rank=int(os.environ["LOCAL_RANK"])
    check(0<=rank<4 and os.environ["WORLD_SIZE"]=="4" and
          os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="0,1,2,3","rank")
    check(opt.out==Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve()/"results","evidence")
    import torch
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    check(base.tw_capture.physical(rank)==rank+2,"device mapping")
    enable_custom_op()
    with torch.inference_mode():
        m=emb.load_rank(rank,"npu:"+str(rank),gemm="linear",pins=cfg["rank_weights"][rank])
        with (opt.out/f"rank-{rank}.jsonl").open("x",buffering=1) as log:
            print(json.dumps(dict(pin=opt.pin,rank=rank,physical=rank+2,worker=os.getpid(),
                                  model=m.manifest),sort_keys=True),file=log)
            for row in cfg["rows"]:
                print(json.dumps(segment(torch,m,ids[row["index"]],row),sort_keys=True),file=log)


def evaluate(event,ends):
    row=event["row"]
    keys=FIELDS if (row["key"],row["start"])==TARGET else ("ba",)
    ok=True
    for side,(offset,total) in zip(base.LABELS,row["loc"]):
        origin=ends[side]
        check((origin["offset"],origin["total"],origin["q"])==(offset,total,row["q"]),"layout")
        check(set(event["refs"][side])==set(base.INPUTS),"missing projections")
        for field in base.INPUTS:
            ref=event["refs"][side][field]
            check(strict24.valid(ref),"reference digest")
            ok &= ref==origin["data"][field]["sha"]
        probe=event["probe"][side]
        check(set(probe)==set(variants(total)),"policies")
        for values in probe.values():
            check(set(values)==set(keys) and all(strict24.valid(x) for x in values.values()),"fields")
        check(all(event["refs"][side][field]==v for field,v in probe["native"].items()),"control")
    check(event["refs"]["A"]["norm_in"]==event["refs"]["R"]["norm_in"],"norm mismatch")
    results={}
    for field in keys:
        per={}
        for policy in variants(1):
            a,r=(event["probe"][s][policy][field] for s in base.LABELS)
            x,y=(event["refs"][s][field] for s in base.LABELS)
            per[policy]=dict(stable=a==r,both=a==x and r==y,both_ref_a=a==r==x,
                             both_ref_r=a==r==y,same_left=a==x,same_right=r==y)
        results[field]=per
    return dict(qualified=ok,comparisons=results)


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
    files={(opt.out.parent/line[66:]).resolve()
           for line in (opt.out.parent/"SHA256SUMS").read_text().splitlines()}
    check(opt.out.name=="results" and set(opt.out.iterdir())==
          {opt.out/f"rank-{i}.jsonl" for i in range(4)} and set(opt.out.iterdir())<=files,
          "rank files")
    summary=Counter()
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
              model["index"]==emb.INDEX and model["weight_sha256"]==cfg["rank_weights"][rank] and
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
            status=evaluate(record,ends)
            rows.append(dict(rank=rank,key=key,start=start,**status))
            summary["segments"]+=1
            if status["qualified"]:
                summary["qualified"]+=1
                for field,policies in status["comparisons"].items():
                    for policy,checks in policies.items():
                        for k,b in checks.items():
                            summary[f"{field}_{policy}_{k}"]+=int(b)
    check(len(workers)==4 and len(rows)==176,"coverage")
    return dict(rows=rows,summary=summary,workers=sha,pin=opt.pin,service=strict24.REFERENCE,
                owner=opt.out.parent.name,formal=False,numerical_gate_passed=False,
                interpretation="Stable and equal to both original services are separate conditions")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","check","run","audit"))
    for name in ("plan","frozen","out"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True))
    cli.add_argument("--pin")
    opt=cli.parse_args()
    if opt.action=="run":
        run(opt)
    elif opt.action=="check":
        base.load_plan(opt.plan,opt.pin)
    else:
        d=plan() if opt.action=="plan" else audit(opt)
        print(json.dumps(d,sort_keys=True,allow_nan=False))
