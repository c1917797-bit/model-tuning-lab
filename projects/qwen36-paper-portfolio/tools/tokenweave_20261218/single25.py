"""Physical-5 sequential holdout. Four weight shards, one real NPU, no TP4 claim."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import hold25 as h
from hold25 import base,strict24,slot,digest,check

HERE=Path(__file__).resolve().parent
PIN="f855b0464ba574cb53a6326dc8f0529ce5215212405279b036151d52817c82ca"
PLAN=HERE/"hold25-plan.json"


def binding():
    cfg=base.load_plan(PLAN,PIN)
    return cfg,base.identity(dict(parent=PIN,mode="sequential_shards",physical=5,
                                   source=digest(__file__)))


def run(f,pin):
    cfg,sha=binding()
    check(pin==sha and digest(f)==cfg["frozen"]==base.FROZEN,"binding")
    d=json.loads(f.read_bytes())
    ids=d["warmup"]+d["requests"]
    import torch as t
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    t.set_num_threads(1)
    t.npu.set_device(0)
    check(t.npu.device_count()==1 and base.tw_capture.physical(0)==5,"physical")
    enable_custom_op()
    root=Path(os.environ["QWEN_RUN_EVIDENCE"])
    with t.inference_mode(),(root/"sequential.jsonl").open("x",buffering=1) as log:
        for i in range(4):
            m=slot.emb.load_rank(i,"npu:0",gemm="linear",pins=cfg["rank_weights"][i])
            print(json.dumps(dict(shard=i,logical=0,physical=5,pin=sha,model=m.manifest)),file=log)
            for row in cfg["rows"]:
                print(json.dumps(h.segment(t,m,ids[row["index"]],row),sort_keys=True),file=log)
            del m


def tally(record,sums,changes,i,refs):
    row=record["row"]
    key,start=row["key"],row["start"]
    group="dev" if key in h.DEV else "held"
    arms=record["arms"]
    check(set(arms)==set(row["sides"]) and strict24.valid(record["norm"]),"sides")
    for s,z in arms.items():
        check(strict24.valid(z["native"]) and set(z["checks"])==set(h.NAMES),"bindings")
        if key in h.DEV:
            ref=refs[s][key,start]["data"]
            check(z["native"]==ref["ba"]["sha"] and record["norm"]==ref["norm_in"]["sha"],
                  "inconsistent with TP4 service")
        for a,b in z["checks"].items():
            gap=row["sides"][s][a]
            n=b["delta"]["values"]
            check(0<=n<=7168*24 and (n==0)==(b["sha"]==z["native"])
                  and strict24.valid(b["sha"]) and (gap or not n),"native delta")
            sums[group][a].update(selected_sides=1,moved_sides=int(gap!=0),changed_sides=int(n!=0),
                                  changed_values=n)
            if n:
                changes.append([a,key,start,i,s,n])
    pairs=record["paired"]
    if len(arms)==1:
        check(not pairs,"missing peer")
        return
    check(set(pairs)=={"native",*h.NAMES},"paired coverage")
    for name in h.NAMES:
        a,b=(arms[s]["checks"][name]["sha"] for s in h.SIDES)
        x,y=(arms[s]["native"] for s in h.SIDES)
        check((x==y)==(pairs["native"]["values"]==0) and
              (a==b)==(pairs[name]["values"]==0),"peer delta")
        sums[group][name].update(pairs=1,stable_before=int(x==y),stable_after=int(a==b),
             fixed=int(a==b and x!=y),broken=int(x==y and a!=b),
             changed_equal_control=int(x==y and (x!=a or y!=b)))


def audit(owner,pin):
    cfg,sha=binding()
    check(sha==pin and h.plan(h.anchor25.HELPERS,h.anchor25.FROZEN)["pin"]==PIN,"selection")
    check((owner/"exit_code").read_text().strip()=="0" and
          json.loads((owner/"physical-mapping.json").read_bytes())==
          dict(physical=5,logical=0,visible_count=1),"owner")
    path=owner/"sequential.jsonl"
    it=iter(map(json.loads,path.read_bytes().splitlines()))
    reports=[HERE/f"tw24-{k}-audit.json" for k in ("a2","r2")]
    check(tuple(map(digest,reports))==strict24.REFERENCE,"service references")
    docs=[json.loads(path.read_bytes()) for path in reports]
    summary={p:{a:Counter() for a in h.NAMES} for p in ("dev","held")}
    changes=[]
    for i in range(4):
        head=next(it)
        model=head["model"]
        check(head["shard"]==model["rank"]==i and head["physical"]==5 and head["logical"]==0 and
              model["index"]==slot.emb.INDEX and model["weight_sha256"]==cfg["rank_weights"][i] and
              model["gemm"]=="torch.nn.functional.linear" and head["pin"]==pin,"worker")
        refs=strict24.traces(docs,i)
        for row in cfg["rows"]:
            record=next(it)
            check(record["row"]==row,"geometry")
            tally(record,summary,changes,i,refs)
    check(next(it,None) is None,"trailing records")
    return dict(owner=owner.name,pin=pin,source_sha=digest(path),summary=summary,changed=changes,
                selected_spans=len(cfg["rows"]),physical=5,measured_tp4=False,formal=False,
                numerical_gate_passed=False,service_validation="only where prior development traces exist")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("--pin")
    cli.add_argument("--owner",type=Path)
    cli.add_argument("--frozen",type=Path)
    opt=cli.parse_args()
    if opt.action=="run":
        run(opt.frozen,opt.pin)
    elif opt.action=="plan":
        print(binding()[1])
    else:
        print(json.dumps(audit(opt.owner,opt.pin),sort_keys=True,allow_nan=False))
