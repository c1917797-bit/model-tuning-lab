"""Independent, hash-pinned evaluator for kernel-target-driven-rsi, standalone mode."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys


SHAPES = ((2346,5120,4096),(2610,5120,3584),(2304,5120,3584))


def check(ok,why):
    if not ok:
        raise ValueError(why)


def put(path,data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)


def module(src):
    spec=importlib.util.spec_from_file_location("xy_linear30",src)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def sample(t,fn,warm=4,n=9):
    for _ in range(warm):
        y=fn()
    t.npu.synchronize()
    pairs=[]
    for _ in range(n):
        a,b=(t.npu.Event(enable_timing=True) for i in range(2))
        a.record()
        for _ in range(4):
            y=fn()
        b.record()
        pairs.append((a,b))
    t.npu.synchronize()
    us=[a.elapsed_time(b)*250 for a,b in pairs]
    check(all(math.isfinite(x) and x>0 for x in us),"invalid timer")
    return y,us


def make_case(m,k,n,baseline):
    return dict(case_id=f"q-{m}x{k}x{n}",input_shape=[[m,k],[n,k]],dtype=["bfloat16"]*2,
                attrs={"transpose_b":True,"scope":"bf16_linear","seed":3000+m},
                baseline_us=baseline,target_us=baseline/1.30)


def campaign(cases):
    script=Path(__file__).resolve()
    return dict(evaluation_backend="standalone",dsl="triton",campaign_id="xy-serve-linear30",
                operator="XYLinear",description="Dynamic BF16 terminal Q projections, exact bit match.",
                soc="Ascend910B4",cann_version="9.2.1",device="0",adapter=str(script),
                adapter_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                cases=cases,target_score=100,max_candidates=6,max_cycles=18)


def run(a):
    import torch as t
    import torch_npu as tn
    check(t.npu.device_count()==1, "require MAIN single device admission")
    t.npu.set_device(0)
    t.set_num_threads(2)
    src=Path.cwd()/"xy_linear30.py"
    measure=a.stage=="calibrate"
    if not measure:
        config=json.loads(a.campaign.read_bytes())
        mod=module(src)
        check([c["input_shape"] for c in config["cases"]]==[[[m,k],[n,k]] for m,k,n in SHAPES],
              "case order")
    cases=[]
    for m,k,n in SHAPES:
        generator=t.Generator(device="cpu").manual_seed(3000+m)
        x,w=[(t.randn((r,k),generator=generator)*0.125).bfloat16().npu() for r in (m,n)]
        check(all(int(tn.get_npu_format(z))==2 for z in (x,w)), "ND tensor expected")
        native=lambda: t.nn.functional.linear(x,w)
        ref=native()
        call=native if measure else lambda: mod.linear(x,w)
        y,us=sample(t,call)
        check(y.dtype==ref.dtype and y.shape==ref.shape and y.device==ref.device,"output ABI")
        cpu,gold=y.cpu(),ref.cpu()
        mismatch=int((cpu.view(t.int16)!=gold.view(t.int16)).sum())
        passed=mismatch==0 and bool(t.isfinite(cpu).all())
        total=statistics.median(us)
        case=make_case(m,k,n,total)
        print(json.dumps(dict(case=case["case_id"],unequal=mismatch,passed=passed,
                              us=us,median=total),allow_nan=False),flush=True)
        if measure:
            check(passed,"native repeat error")
            cases.append(case)
        else:
            cases.append(dict(case_id=case["case_id"],passed=passed,elapsed_us=total))
        del x,w,y,ref
    if measure:
        put(a.campaign,campaign(cases))
    else:
        put(a.report,dict(operator="XYLinear",cases=cases))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["build","install","evaluate","calibrate"])
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    if a.stage in ("build","install"):
        src=Path.cwd()/"xy_linear30.py"
        check(src.is_file() and not src.is_symlink(),"kernel source")
        compile(src.read_bytes(),str(src),"exec")
        print("JIT compilation deferred to the untimed first invocation",flush=True)
    else:
        run(a)
