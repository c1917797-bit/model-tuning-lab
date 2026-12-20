"""Single-chip transfer diagnostic on physical 5, no TP4 claim.

Use the layer-0 BA shard normally assigned to TP rank 1. Predict grouping
from synthetic cancellation alone before loading real prompt embeddings.
Check each actual BF16 row over rotations at fixed M. The old two orders
must reproduce their original TP4 digests on this independent device.
"""
import argparse
import json
import os
from pathlib import Path
import kprobe25 as kp
import hold25 as h
from hold25 import base,strict24,slot,digest,check

HERE=Path(__file__).resolve().parent
KPIN="3fdcb89850612feb975c10b4741a9f301caa00a2160825294b2c12ade8315dd1"
PROFILE=(1,2,128,384,768,1920)
START=49280
N=7168
TP=1
KEY="request-28"


def source():
    cfg=base.load_plan(HERE/"row25-plan.json",h.PIN)
    kp.load_plan(HERE/"kprobe25-plan.json",KPIN)
    row,=[r for r in cfg["rows"] if r["key"]==KEY and r["start"]==START]
    check(row["loc"]==[[20,7188],[18,7186]] and row["q"]==N,"target")
    return dict(row=row,weights=cfg["rank_weights"][TP],kpin=KPIN,pin=h.PIN,
                rotations=list(PROFILE),physical=5,logical=0,shard=TP,
                sources={f:digest(HERE/f) for f in ("transfer25r.py","hold25.py","anchor25.py")})


def analyze(labels,a,b,d,shift):
    same=[labels[d+i]==labels[d+(i+shift)%len(a)] for i in range(len(a))]
    diff=(a!=b)
    tally=diff.sum(axis=1)
    return dict(shift=shift,eligible_rows=len(same),same_class=sum(same),
                changed_same=int(tally[same].sum()),changed_total=int(tally.sum()),
                rows_changed=int((tally>0).sum()),probe_changed=bool(diff[2669,14]))


def joint(blocks):
    check(len(blocks)==4,"banks")
    widths=sorted({m for m,_ in kp.ANCHORS.values()})
    return kp.summary({m:list(zip(*(kp.expand(item[m]) for item in blocks))) for m in widths})[0]


def run(pin,f):
    cfg=source()
    check(base.identity(cfg)==pin and digest(f)==base.FROZEN,"binding")
    import torch as t
    import torch_npu as npu
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    t.set_num_threads(1)
    t.npu.set_device(0)
    check(t.npu.device_count()==1 and base.tw_capture.physical(0)==5,"wrong physical")
    enable_custom_op()
    device=t.device("npu:0")
    with t.inference_mode():
        banks=kp.load_plan(HERE/"kprobe25-plan.json",KPIN)["banks"]
        blocks=[]
        for bank in banks:
            weights=[kp.nd(t,npu,kp.weight(t,b).to(device),kp.N,device) for b in bank]
            blocks.append({m:kp.segment(t,npu,device,m,weights) for _,m in cfg["row"]["loc"]})
        labels=joint(blocks)
        doc=json.loads(f.read_bytes())
        ids=(doc["warmup"]+doc["requests"])[cfg["row"]["index"]][START:START+N]
        model=slot.emb.load_rank(TP,device,gemm="linear",pins=cfg["weights"])
        sides={}
        for name,(offset,total) in zip(base.LABELS,cfg["row"]["loc"]):
            z=model.project(ids,offset=offset,total=total)
            original=z["ba"].contiguous()
            norm=z["norm_in"].contiguous()
            a=original.cpu().view(t.int16).numpy()
            rows=[]
            for shift in PROFILE:
                x=norm.new_zeros((total,5120))
                x[offset:offset+shift].copy_(norm[-shift:])
                x[offset+shift:].copy_(norm[:-shift])
                got=model.gemm(x,model.weights["ba"],None)[offset:]
                after=t.cat((got[shift:],got[:shift]),dim=0)
                rows.append(analyze(labels[total],a,after.cpu().view(t.int16).numpy(),offset,shift))
            sides[name]=dict(norm_in=base.snap(t,norm),ba=base.snap(t,original),rows=rows,
                             classes=len(set(labels[total])),label_digest=base.identity(labels[total]))
        root=Path(os.environ["QWEN_RUN_EVIDENCE"])
        with (root/"transfer.json").open("x") as fh:
            print(json.dumps(dict(cfg=cfg,pin=pin,sides=sides,bank_hash=base.identity(blocks)),
                             sort_keys=True),file=fh)


def audit(pin,root):
    cfg=source()
    check(base.identity(cfg)==pin,"source")
    check((root/"exit_code").read_text().strip()=="0" and
          json.loads((root/"physical-mapping.json").read_bytes())==
          dict(physical=5,logical=0,visible_count=1),"owner")
    path=root/"transfer.json"
    d=json.loads(path.read_bytes())
    check(d["pin"]==pin and d["cfg"]==cfg,"execution")
    refs=[HERE/f"tw24-{k}-audit.json" for k in ("a2","r2")]
    check(tuple(map(digest,refs))==strict24.REFERENCE,"reference")
    traces=strict24.traces([json.loads(r.read_bytes()) for r in refs],TP)
    for k in base.LABELS:
        ref=traces[k][KEY,START]["data"]
        z=d["sides"][k]
        check(all(z[name]==ref[name]["sha"] for name in ("norm_in","ba")),"TP4 reference")
        check([r["shift"] for r in z["rows"]]==list(PROFILE) and
              all(r["eligible_rows"]==N and 0<=r["changed_same"]<=r["changed_total"]<=N*24 and
                  0<=r["same_class"]<=N for r in z["rows"]),"coverage")
    return dict(owner=root.name,pin=pin,source_sha=digest(path),verified_tp4_inputs=True,
                measured_tp4=False,formal=False,sides=d["sides"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("--pin")
    cli.add_argument("--owner",type=Path)
    cli.add_argument("--frozen",type=Path)
    opt=cli.parse_args()
    if opt.action=="run":
        run(opt.pin,opt.frozen)
    elif opt.action=="plan":
        print(base.identity(source()))
    else:
        print(json.dumps(audit(opt.pin,opt.owner),sort_keys=True,allow_nan=False))
