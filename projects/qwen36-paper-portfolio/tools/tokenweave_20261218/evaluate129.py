"""S129 standalone kernel-target-driven-rsi screen on two real S38 GEMMs.

One immutable rank-zero frame, one piece. The Down input is the captured
activation, never a candidate's output. Only run(x, weight) is timed. The
native SwiGLU, frozen service comparisons and weight transforms are untimed.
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


HERE=Path(__file__).resolve().parent
KERNEL="xy_linear30.py"
OP="S129Linear"
CASES=(("gateup",2304,5120,8704),("down",2304,4352,5120))
FRAME="de1c595c3c658018bf08a78cd78e55a02335bda30ab4e26c735290c57951e38f"
ORDER="352b872487a0a98ca14fbeb8d15fa36a4ababe69a9566eadaa96b48f410ddf1e"
SHAPES=dict(norm1=(7184,5120),wup=(8704,5120),up=(7184,8704),
            act=(7184,4352),wd=(5120,4352),down=(7184,5120))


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


def rows():
    # tri21_flow's first 192 rows of each of the twelve original zones.
    starts=[(7184*j+11)//12 for j in range(12)]
    front=[i for offset in (0,192) for j in starts for i in range(j+offset,j+offset+192)]
    used=set(front)
    ordered=front+[i for i in range(7184) if i not in used]
    check(sorted(ordered)==list(range(7184)) and
          sha256(",".join(map(str,ordered)).encode()).hexdigest()==ORDER,"S38 row map")
    return ordered[:2304]


def root():
    return HERE.parent.parent/"q38tw-frame03.RBT4Om1Z/candidate/q38_tw_frames/rank-0"


def inputs(t):
    folder=root()
    check(not folder.is_symlink() and not folder.stat().st_mode & 0o077,"private capture")
    info=json.loads(read(folder/"17.json",FRAME))
    check((info["step"],info["rank"],info["layer"],sum(info["q"]))==(17,0,3,7184),
          "frame identity")
    ids=t.tensor(rows(),dtype=t.long)
    result={}
    for key,shape in SHAPES.items():
        spec=info["tensors"][key]
        path=folder/("17-"+key+".bin")
        check(spec["shape"]==list(shape) and path.stat().st_mode & 0o777==0o600
              and path.stat().st_size==math.prod(shape)*2,"capture geometry or permissions")
        raw=bytearray(read(path,spec["sha256"]))
        x=t.frombuffer(raw,dtype=t.bfloat16).reshape(shape)
        check(bool(t.isfinite(x).all()),"nonfinite captured operand")
        result[key]=x if key in ("wup","wd") else x.index_select(0,ids)
    return result


def case(name,m,k,n,anchor):
    check((name,m,k,n) in CASES and type(anchor) in (float,int)
          and math.isfinite(anchor) and anchor>0,"case")
    return dict(case_id="s17-p0-"+name,input_shape=[[m,k],[n,k]],dtype=["bfloat16"]*2,
                attrs=dict(transpose_b=True,step=17,piece=0,scope="bf16_linear",projection=name),
                baseline_us=anchor,target_us=anchor/1.30)


def campaign(cases):
    script=Path(__file__).resolve()
    return dict(evaluation_backend="standalone",dsl="triton",campaign_id="s129-linear-bf16",
                operator=OP,description="S38 GateUp and Down independent BF16 linear calls.",
                soc="Ascend910B4",cann_version="9.2.1",device="0",adapter=str(script),
                adapter_sha256=sha256(script.read_bytes()).hexdigest(),
                cases=cases,target_score=100,max_candidates=8,max_cycles=18)


def source(a):
    src=Path.cwd()/KERNEL
    native=HERE/"native129.py"
    check(src.is_file() and not src.is_symlink() and native.is_file()
          and not native.is_symlink(),"kernel source")
    digest=sha256(src.read_bytes()).hexdigest()
    baseline=digest==sha256(native.read_bytes()).hexdigest()
    if a.stage=="calibrate":
        check(baseline,"native calibration only")
    else:
        cfg=json.loads(a.campaign.read_bytes())
        check(a.stage=="evaluate" and a.report is not None and
              len(cfg["cases"])==len(CASES) and cfg["operator"]==OP and
              cfg["cases"]==[case(*spec,c["baseline_us"]) for spec,c in zip(CASES,cfg["cases"])],
              "campaign cases")
    return src,digest,baseline


def load(src):
    spec=importlib.util.spec_from_file_location("xy_linear30",src)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def bitdiff(t,x,y):
    check(x.dtype==y.dtype==t.bfloat16 and x.shape==y.shape,"BF16 shape")
    check(bool(t.isfinite(x).all()) and bool(t.isfinite(y).all()),"nonfinite")
    return int((x.contiguous().view(t.int16)!=y.contiguous().view(t.int16)).sum())


def compare(t,y,gold):
    check(y.device.type=="npu" and y.device.index==t.npu.current_device(),"NPU operand")
    return bitdiff(t,y.detach().cpu(),gold)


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


def operands(data,name):
    if name=="gateup":
        return data["norm1"],data["wup"],data["up"]
    check(name=="down","unknown projection")
    return data["act"],data["wd"],data["down"]


def measure(t,tn,data,spec,fn,baseline):
    name,m,k,n=spec
    host,w,gold=operands(data,name)
    check(tuple(host.shape)==(m,k) and tuple(w.shape)==(n,k)
          and tuple(gold.shape)==(m,n),"GEMM dimensions")
    x,nd=host.npu(),w.npu()
    check(tn.get_npu_format(x)==tn.get_npu_format(nd)==2,"ND input and weight")
    gate=name=="gateup"
    ref_weight=tn.npu_format_cast(nd,29) if gate else nd
    weight=ref_weight if baseline else nd
    def validate():
        check(tn.get_npu_format(ref_weight)==(29 if gate else 2) and
              tn.get_npu_format(weight)==(29 if gate and baseline else 2)
              and compare(t,x,host)==compare(t,nd,w)==0,"input mutation")
        if gate:
            check(compare(t,tn.npu_format_cast(ref_weight,2),w)==0,"NZ round trip")
    validate()
    def verify(output):
        check(output.device==x.device and output.shape==gold.shape and output.dtype==t.bfloat16,
              "linear output ABI")
        mismatch=compare(t,output,gold)
        act=compare(t,t.ops.npu.npu_swiglu(output),data["act"]) if gate else None
        return mismatch,act
    # Compare against both an independent native call and the captured
    # service. Exact agreement makes the frozen output a valid reference.
    ref=t.nn.functional.linear(x,ref_weight)
    check(verify(ref)==(0,0 if gate else None),"native differs from frozen service")
    del ref
    call=lambda:fn(x,weight)
    before,act_before=verify(call())
    validate()
    y,times,walls=sample(t,call)
    after,act_after=verify(y)
    validate()
    passed=before==after==0 and (not gate or act_before==act_after==0)
    return dict(witness_mismatch=before,output_mismatch=after,
                activation_witness_mismatch=act_before,activation_output_mismatch=act_after,
                nz=gate and baseline,passed=passed,device_us=times,wall_us=walls)


def run(a):
    src,digest,baseline=source(a)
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
    mod=load(src)
    data=inputs(t)
    results=[]
    for spec in CASES:
        rec=measure(t,tn,data,spec,mod.run,baseline)
        elapsed=median(rec["device_us"])
        c=case(*spec,elapsed)
        rec.update(id=c["case_id"],mode=a.stage,source=digest,physical=dev,
                   native=baseline,frame_rank=0,formal=False)
        print("S129 "+json.dumps(rec,allow_nan=False,sort_keys=True),flush=True)
        if calibrate:
            check(rec["passed"],"native calibration failed")
        results.append(c if calibrate else
                       dict(case_id=c["case_id"],passed=rec["passed"],elapsed_us=elapsed))
    check(physical(0)==dev and len(results)==2 and sha256(src.read_bytes()).hexdigest()==digest,
          "device, source or case coverage")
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
