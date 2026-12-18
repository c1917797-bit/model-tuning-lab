"""Standalone true-frame run of the interleaved projection pipeline. Never serve a trial result."""
import argparse
from datetime import timedelta
from importlib.metadata import version
import json
import os
from pathlib import Path
import tw_capture as source
import tw_inputs
import tw_weave as flow

WARM=2
PAIRS=8


def test_frame(t,dist,d,extra,ar,norm):
    n=len(d["x"])
    device=d["x"].device
    def ar_in_place(z):
        dist.all_reduce(z)
        return z
    def verify(out):
        flags=[]
        for name in flow.FIELDS:
            a,b=out[name],d[name]
            source.check(a.shape==b.shape and a.dtype==b.dtype==t.bfloat16,"invalid output "+name)
            flags.append(((a.view(t.int16)==b.view(t.int16)) & t.isfinite(a)).all())
        return [key for key,ok in zip(flow.FIELDS,t.stack(flags).tolist()) if not ok]
    def agree(ok):
        flag=t.tensor([int(ok)],device=device,dtype=t.int32)
        dist.all_reduce(flag)
        return int(flag.item())==4
    def event():
        e=t.npu.Event(enable_timing=True)
        e.record()
        return e
    baseline=verify(flow.compute(t,d,ar,norm,trace=True))
    result=dict(baseline=baseline,trials=[])
    if not agree(not baseline):
        return result
    for k in flow.cuts(n):
        order=flow.indices(t,device,n,k)
        profile={}
        start=event()
        failed=verify(flow.compute(t,d,ar,norm,order,k,extra,True,profile))
        t.npu.synchronize()
        serial=verify(flow.compute(t,d,ar,norm,order,k,None,True))
        trial=dict(cut=k,failed=failed,serial=serial,samples=[])
        result["trials"].append(trial)
        if not agree(not failed and not serial):
            continue
        timeline={key:start.elapsed_time(v) for key,v in profile.items()}
        trial["events"]=timeline
        modes=[("native",None,None,None),("serial",order,k,None),("overlap",order,k,extra)]
        for i in range(WARM+PAIRS):
            row={}
            for name,index,cut,stream in (modes if i%2==0 else modes[::-1]):
                dist.barrier()
                t.npu.synchronize()
                a=event()
                value=flow.compute(t,d,ar_in_place,norm,index,cut,stream)
                b=event()
                b.synchronize()
                good=all(t.equal(tensor.view(t.int16),d[key].view(t.int16)) for key,tensor in value.items())
                row[name]=[a.elapsed_time(b),bool(good)]
                del value
            trial["samples"].append(row)
    return result


def run(root, out, pinned):
    check = source.check
    rank = int(os.environ["RANK"])
    check(0 <= rank < 4 and os.environ["WORLD_SIZE"] == os.environ["LOCAL_WORLD_SIZE"] == "4"
          and int(os.environ["LOCAL_RANK"]) == rank and os.environ.get("TORCHELASTIC_RESTART_COUNT") == "0"
          and os.getenv("HCCL_DETERMINISTIC") == "true"
          and os.getenv("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3", "not a fresh single-node TP4")
    check(out.is_dir() and not out.is_symlink() and (out.stat().st_mode & 0o077) == 0
          and not (out/f"rank-{rank}.json").exists(), "fresh private output required")
    plan = tw_inputs.plan(root, hash_rank=rank)
    check(pinned == plan["plan_sha"] and all(f["native_agrees"] for f in plan["frames"]),
          "CPU plan or archived rank agreement")
    # Keep visible device scope and deterministic mode under the launcher.
    for name in source.ENV:
        value = plan["frames"][0]["env"][name]
        check(all(f["env"][name] == value for f in plan["frames"]), "configuration changed")
        if name not in ("HCCL_DETERMINISTIC", "ASCEND_RT_VISIBLE_DEVICES"):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        check(os.getenv(name) == value, "replay environment "+name)
    check(version("torch-npu") == "2.10.0.post7", "runtime version")
    import numpy as np
    import torch
    import torch_npu  # noqa: F401   # register HCCL and NPU
    from torch import distributed as dist
    from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op
    bootstrap_custom_op_env()
    torch.npu.set_device(rank)
    physical = source.physical(rank)
    check(physical == rank + 2, "wrong physical mapping")

    enable_custom_op()
    result=dict(plan_sha=pinned,rank=rank,physical=physical,driver=source.sha(__file__),
                inputs=source.sha(tw_inputs.__file__),core=source.sha(flow.__file__),frames=[])
    dist.init_process_group("hccl",init_method="env://",timeout=timedelta(seconds=150))
    try:
        extra=torch.npu.Stream()
        def ar(a):
            b=a.clone()
            dist.all_reduce(b)
            return b
        def norm(y,r,w):
            u,_,v=torch.ops._C_ascend.npu_add_rms_norm_bias(y,r,w,None,1e-6)
            return u,v
        with torch.inference_mode():
            for f in plan["frames"]:
                d=tw_inputs.load(root,rank,f["step"],f["metadata"][rank])
                z=test_frame(torch,dist,d,extra,ar,norm)
                del d
                z.update(step=f["step"],layer=f["layer"],rows=f["rows"])
                result["frames"].append(z)
                print("frame",rank,f["step"],z["baseline"],[(j["cut"],j["failed"],len(j["samples"])) for j in z["trials"]],flush=True)
    finally:
        dist.destroy_process_group()
    with (out / f"rank-{rank}.json").open("x") as stream:
        print(json.dumps(result,sort_keys=True,allow_nan=False),file=stream)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--plan-sha", required=True)
    a = p.parse_args()
    run(a.candidate, a.output, a.plan_sha)
