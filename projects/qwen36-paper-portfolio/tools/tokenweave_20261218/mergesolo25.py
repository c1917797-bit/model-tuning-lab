"""NPU 5 original rank-3 frames. Local placement only, no TP4 or HCCL."""
import argparse
import json
import os
from pathlib import Path
import time
import join25 as j
from join25 import check,runner,sha,identity,ARMS,BURST,N,FRAMES

PARENT="240d3d6c23b695671735885df2a9668b93290bc834b2a1bacb08d59507159125"
KEYS=("norm2","q")
RANK=3


def plan(root):
    cfg,frames=j.plan(root,RANK)
    check(cfg["pin"]==PARENT,"parent")
    return cfg,frames,identity([PARENT,sha(__file__),5,RANK,list(KEYS)])


def values(root,frame,t):
    # The single owner exposes physical 5 as logical 0. Load the original
    # rank-3 output fields only. No weights or replayed collective inputs.
    import numpy as np
    lib=runner.tw_inputs
    step=frame["step"]
    folder=root/lib.PLUGIN/"rank-3"
    lib.private(folder)
    path=folder/f"{step}.json"
    check(sha(path)==frame["metadata"][RANK],"capture")
    rec=json.loads(path.read_bytes())
    check((rec["step"],rec["rank"])==(step,RANK),"frame")
    shapes=lib.shapes(sum(rec["q"]),lib.LAYERS[step])
    data={}
    for name in KEYS:
        info=rec["tensors"][name]
        check(info["shape"]==shapes[name],"shape")
        raw=lib.raw(folder,step,name,info)
        check(sha(raw)==info["sha256"],"field")
        x=t.from_numpy(np.fromfile(raw,dtype=np.int16).reshape(info["shape"])).view(t.bfloat16)
        check(bool(t.isfinite(x).all()),"nonfinite")
        data[name]=x.to("npu:0")
    return data


def sample(t,arm,retain,d,parts,inv,route):
    def compute():
        out={}
        for name in KEYS:
            xs=parts[name]
            if arm=="A":
                out[name]=t.index_select(t.cat(xs),0,inv)
            elif arm=="B":
                out[name]=j.grid25.merge(t,xs,route["rows"],route["k"])
            else:
                check(arm=="C","unknown")
                out[name]=j.screen.scatter(t,xs,route["logical"])
        return out
    t.npu.synchronize()
    t.npu.reset_peak_memory_stats()
    initial=t.npu.memory_allocated()
    start=time.perf_counter_ns()
    saved,ms=j.screen.base.burst(t,compute,2,retain)
    wall=(time.perf_counter_ns()-start)*1e-6
    peak=t.npu.max_memory_allocated()-initial
    bad=[runner.failed(t,x,d,KEYS) for x in saved]
    check(not any(bad),"mismatch")
    return dict(base=initial,peak=peak,burst_ms=ms,wall_ms=wall,failed=bad)


def replay(t,d,route):
    n=len(d["q"])
    k=route["k"]
    idx,inv=j.xy.deployed().indices(t,d["q"].device,n,k)
    check(identity([idx.cpu().tolist(),inv.cpu().tolist()])==route["selector_sha"],"indices")
    views=(idx[:k],idx[k:2*k],idx[2*k:])
    parts={name:tuple(t.index_select(x,0,z) for z in views) for name,x in d.items()}
    result={"samples":[]}
    for i in range(-1,N):
        order=list(ARMS) if i<0 else j.replay.sequence(i)
        vals={a:sample(t,a,i<0,d,parts,inv,route) for a in order}
        if i<0:
            result["trace"]=vals
        else:
            result["samples"].append(dict(order=order,values=vals))
    return result


def run(root,pin):
    cfg,frames,key=plan(root)
    check(key==pin,"pin")
    import torch as t
    import torch_npu
    import tw_capture
    t.set_num_threads(1)
    t.npu.set_device(0)
    check(t.npu.device_count()==1 and tw_capture.physical(0)==5,"wrong physical")
    folder=Path(os.environ["QWEN_RUN_EVIDENCE"])
    with t.inference_mode(),(folder/"placement.jsonl").open("x",buffering=1) as log:
        for f,(step,layer,n) in zip(frames,FRAMES,strict=True):
            check(f["step"]==step,"index")
            rec=replay(t,values(root,f,t),cfg["runs"][str(n)])
            print(json.dumps(dict(rec,pin=key,physical=5,step=step,layer=layer,rows=n),
                             sort_keys=True,allow_nan=False),file=log)


def audit(root,owner,pin):
    _,_,key=plan(root)
    check(pin==key and (owner/"exit_code").read_text().strip()=="0" and
          json.loads((owner/"physical-mapping.json").read_bytes())==
          dict(physical=5,logical=0,visible_count=1),"owner")
    path=owner/"placement.jsonl"
    frames=[]
    for rec,(step,layer,n) in zip(map(json.loads,path.read_bytes().splitlines()),FRAMES,strict=True):
        check((rec["pin"],rec["physical"],rec["step"],rec["layer"],rec["rows"])==
              (pin,5,step,layer,n) and len(rec["samples"])==N,"frame")
        for i,row in enumerate([dict(order=list(ARMS),values=rec["trace"])]+rec["samples"],-1):
            check(row["order"]==(list(ARMS) if i<0 else j.replay.sequence(i))
                  and set(row["values"])==set(ARMS),"chain order or coverage")
            for x in row["values"].values():
                j.screen.valid(x,BURST if i<0 else 1)
        frames.append(dict(rows=n,pairs={b+"_vs_"+a:j.replay.comparison([rec],a,b)
                           for a,b in (("A","B"),("A","C"),("C","B"))}))
    return dict(owner=owner.name,pin=pin,source_sha=sha(path),frames=frames,physical=5,
                checks=len(FRAMES)*len(KEYS)*len(ARMS)*(BURST+N),measured_tp4=False,
                formal=False,scope="rank-3 norm2 and Q placement only",model_claim=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("--pin")
    cli.add_argument("--owner",type=Path)
    cli.add_argument("--root",type=Path,required=True)
    opt=cli.parse_args()
    if opt.action=="run":
        run(opt.root,opt.pin)
    elif opt.action=="plan":
        print(plan(opt.root)[2])
    else:
        print(json.dumps(audit(opt.root,opt.owner,opt.pin),sort_keys=True,allow_nan=False))
