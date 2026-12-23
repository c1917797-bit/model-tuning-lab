"""CODA operator screen on unmodified Q32 projection-chain source frames.

The pinned evaluator is independent of each CRC snapshot. It validates both
preactivation halves and the materialized output against frozen BF16 values.
No private tensors, row digests or weights in reports. Production clocks
exclude the witness invocation. Kernel errors never become measurements.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time

# Two distinct real frames. The first and tail portions follow the three-piece
# S38 arrangement; the other two captured steps are not for candidate selection.
FRAMES=((17,3,7184,"de1c595c3c658018bf08a78cd78e55a02335bda30ab4e26c735290c57951e38f"),
        (48,19,7722,"1840e90a5e85a95992f3093581e9676bffa5d89498c4efc34a256ed859eefc2e"))
CASES=((17,0,2304),(17,2,2576),(48,0,2688),(48,2,2346))
HERE=Path(__file__).resolve().parent
KERNEL="xy_linear30.py"
OP="Coda83Pair"


def check(ok,label):
    if not ok:
        raise ValueError(label)


def put(path,data):
    with path.open("x") as f:
        print(json.dumps(data,sort_keys=True,allow_nan=False),file=f)


def read(path,pin):
    check(path.resolve(strict=True)==path and path.is_file(),"source")
    b=path.read_bytes()
    check(sha256(b).hexdigest()==pin,"digest "+path.name)
    return b


def layout(n):
    k=((n+576)//1152)*384
    m=k//12
    zones=[(n*j+11)//12 for j in range(12)]
    order=[i for d in (0,m) for z in zones for i in range(z+d,z+d+m)]
    front=set(order)
    out=order+[i for i in range(n) if i not in front]
    check(sorted(out)==list(range(n)) and k in (2304,2688),"S38 gather")
    return out[:k],out[k:2*k],out[2*k:]


def path83():
    return HERE.parent.parent/"q38tw-frame03.RBT4Om1Z/candidate/q38_tw_frames/rank-0"


def frames():
    root=path83()
    check(not root.stat().st_mode & 0o077 and not root.is_symlink(),"private capture")
    for step,layer,n,pin in FRAMES:
        info=json.loads(read(root/f"{step}.json",pin))
        check((info["step"],info["rank"],info["layer"],sum(info["q"]))==(step,0,layer,n),
              "frame binding")
        yield step,info["tensors"],layout(n)


def case(s,i,m,anchor):
    check((s,i,m) in CASES and math.isfinite(anchor) and anchor>0,"case")
    return dict(case_id=f"s{s}-p{i}-{m}",input_shape=[[m,5120],[8704,5120]],dtype=["bfloat16"]*2,
                attrs={"transpose_b":True,"step":s,"piece":i,"scope":"bf16_gateup_swiglu"},
                baseline_us=anchor,target_us=anchor/1.30)


def campaign(cases):
    script=Path(__file__).resolve()
    return dict(evaluation_backend="standalone",dsl="triton",campaign_id="coda83-paired-bf16",
                operator=OP,description="GateUp and SwiGLU on S38 real mixed projection rows.",
                soc="Ascend910B4",cann_version="9.2.1",device="0",adapter=str(script),
                adapter_sha256=sha256(script.read_bytes()).hexdigest(),
                cases=cases,target_score=100,max_candidates=8,max_cycles=18)


def load(src):
    spec=importlib.util.spec_from_file_location("xy_linear30",src)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def unpack(t,step,key,spec,shape):
    check(spec["shape"]==list(shape),"tensor geometry")
    path=path83()/f"{step}-{key}.bin"
    check(path.stat().st_mode & 0o777==0o600,"permissions")
    raw=bytearray(read(path,spec["sha256"]))
    value=t.frombuffer(raw,dtype=t.bfloat16).reshape(shape)
    check(bool(t.isfinite(value).all()),"finite input")
    return value


def compare(t,y,gold):
    check(y.device.type=="npu" and y.shape==gold.shape and y.dtype==gold.dtype==t.bfloat16,
          "output contract")
    host=y.detach().cpu().contiguous()
    check(bool(t.isfinite(host).all()),"nonfinite output")
    return int((host.view(t.int16)!=gold.view(t.int16)).sum())


def sample(t,call):
    for _ in range(3):
        y=call()
    times=[]
    walls=[]
    for _ in range(9):
        a,b=[t.npu.Event(enable_timing=True) for i in range(2)]
        t.npu.synchronize()
        tic=time.perf_counter_ns()
        a.record()
        for j in range(4):
            y=call()
        b.record()
        b.synchronize()
        walls.append((time.perf_counter_ns()-tic)/4000)
        times.append(a.elapsed_time(b)*250)
    check(all(math.isfinite(x) and x>0 for x in times+walls),"timer")
    return y,times,walls


def run(a):
    import torch as t
    import torch_npu as tn
    from tw_capture import physical
    t.set_num_threads(2)
    t.npu.set_device(0)
    dev=physical(0)
    check(t.npu.device_count()==1 and dev in (2,3,4,5) and
          os.environ["ASCEND_RT_VISIBLE_DEVICES"]==str(dev-2),"MAIN device mapping")
    t.npu.config.allow_internal_format=True
    calibrate=a.stage=="calibrate"
    src=Path.cwd()/KERNEL
    digest=sha256(src.read_bytes()).hexdigest()
    baseline=sha256((HERE/"native83.py").read_bytes()).hexdigest()
    use_nz=digest==baseline
    if calibrate:
        check(use_nz,"baseline only")
    else:
        cfg=json.loads(a.campaign.read_bytes())
        check(len(cfg["cases"])==len(CASES) and cfg["operator"]==OP and
              cfg["cases"]==[case(s,i,m,c["baseline_us"]) for (s,i,m),c in zip(CASES,cfg["cases"])],
              "campaign cases")
    mod=load(src)
    results=[]
    for step,meta,parts in frames():
        n=sum(map(len,parts))
        x,w,up,act=[unpack(t,step,key,meta[key],shape) for key,shape in
                    (("norm1",(n,5120)),("wup",(8704,5120)),("up",(n,8704)),("act",(n,4352)))]
        nd=w.npu()
        check(tn.get_npu_format(nd)==2,"ND weight")
        weight=tn.npu_format_cast(nd,29) if use_nz else nd
        check(tn.get_npu_format(weight)==(29 if use_nz else 2) and
              compare(t,tn.npu_format_cast(weight,2) if use_nz else weight,w)==0,"weight roundtrip")
        for piece in (0,2):
            idx=t.tensor(parts[piece],dtype=t.long)
            v=x.index_select(0,idx).npu()
            check(tn.get_npu_format(v)==2,"ND operand")
            g=up.index_select(0,idx)
            gold=act.index_select(0,idx)
            pre,answer=mod.probe(v,weight)
            bad1=compare(t,pre,g)
            bad2=compare(t,answer,gold)
            del pre,answer
            y,times,walls=sample(t,lambda: mod.linear(v,weight))
            bad3=compare(t,y,gold)
            check(compare(t,v,x.index_select(0,idx))==0,"activation changed")
            ok=bad1==bad2==bad3==0
            c=case(step,piece,len(idx),median(times))
            rec=dict(id=c["case_id"],mode=a.stage,source=digest,nz=use_nz,physical=dev,
                     pre_mismatch=bad1,witness_mismatch=bad2,output_mismatch=bad3,
                     passed=ok,device_us=times,wall_us=walls)
            print("CODA83 "+json.dumps(rec,allow_nan=False),flush=True)
            if calibrate:
                check(ok,"S38 native vs frozen BF16")
            results.append(c if calibrate else
                           dict(case_id=c["case_id"],passed=ok,elapsed_us=median(times)))
        check(compare(t,tn.npu_format_cast(weight,2) if use_nz else weight,w)==0,"weight mutation")
    check(physical(0)==dev and len(results)==len(CASES),"device and coverage")
    put(a.campaign if calibrate else a.report,
        campaign(results) if calibrate else dict(operator=OP,cases=results))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["build","install","evaluate","calibrate"])
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    if a.stage in ("build","install"):
        src=Path.cwd()/KERNEL
        check(src.is_file() and not src.is_symlink(),"source")
        compile(src.read_bytes(),str(src),"exec")
    else:
        run(a)
