"""Frozen TP4 projection-only queue replay. No serving or end-to-end claims."""
import argparse
import hashlib
from itertools import permutations
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
FFN = Path(os.getenv("Q38_FFN_LIB",HERE.parent/"reformer_20261218")).resolve()
TW = Path(os.getenv("Q38_TW_LIB",HERE)).resolve()
VARIANT_PIN = "db3f0d65fe1d5dcf3e7baf661d3cbba309aadf1fd214412cfb60ecaa4964dd09"
CAPTURE = "8331460ac2dc1a241ab1abb1256a259aae3a367e2faf6865588d8bc0db8ee04b"
ARMS = ("weave1","select1","select2")
ORDERS = list(permutations(ARMS))
BURST, WARM, PAIRS = 6, 2, 12
N = WARM+PAIRS


def deployed(folder):
    folder = Path(folder).resolve(strict=True)
    def checked(name,pin):
        path = folder/name
        if not path.is_file() or path.is_symlink():
            raise ValueError("invalid variant path "+name)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=pin:
            raise ValueError("deployment drift "+name)
        return data
    manifest = json.loads(checked("LEAN_VARIANT.json",VARIANT_PIN))
    for name,pin in manifest["files"].items():
        checked(name,pin)
    def module(name):
        key = name+".py"
        source = checked(key,manifest["files"][key])
        mod = ModuleType(name)
        mod.__file__ = str(folder/key)
        exec(compile(source,mod.__file__,"exec"),mod.__dict__)
        return mod
    control = module("tw_stream")
    old = sys.modules.get("tw_stream")
    sys.modules["tw_stream"] = control
    try:
        lean = module("tw_lean")
    finally:
        if old is None:
            del sys.modules["tw_stream"]
        else:
            sys.modules["tw_stream"] = old
    if lean.RESTORE!="select" or lean.reference is not control:
        raise ValueError("variant path")
    return control,lean,manifest["files"]


if "Q38_VARIANT" in os.environ:
    control,lean,pins = deployed(os.environ["Q38_VARIANT"])
    sys.modules["tw_stream"] = control
sys.path.insert(0,str(FFN))
import ffn_replay as runner
from audit_tw import check, identity, read, sha

reference_plan = runner.plan
FIELDS = ("res2","norm2","q")


def sequence(i):
    return list(ORDERS[(i-WARM)%len(ORDERS)])


def plan(root,rank=None):
    check("Q38_VARIANT" in os.environ and runner.tw_stream is control and
          Path(runner.__file__).resolve()==FFN/"ffn_replay.py" and
          Path(runner.tw_inputs.__file__).resolve()==TW/"tw_inputs.py" and runner.OUTPUTS==FIELDS,
          "replay libraries")
    original,frames = reference_plan(root,rank)
    check(original["plan_sha"]==CAPTURE,"wrong capture")
    sources = dict(original["sources"])
    sources.update({name:sha(HERE/name) for name in ("depth_replay.py","depth_owner.sh")})
    sources.update({"LEAN_VARIANT.json":VARIANT_PIN,"tw_lean.py":pins["tw_lean.py"],
                    "tw_live.py":pins["tw_live.py"]})
    check(all(sha(m.__file__)==pins[Path(m.__file__).name] for m in (control,lean)),
          "loaded module drift")
    cfg = dict(sources=sources,plan_sha=CAPTURE,arms=list(ARMS),burst=BURST,
               warm=WARM,pairs=PAIRS,fields=list(FIELDS),projection_chain_only=True,
               retained_checks_per_arm=BURST,timed_tail_checks_per_arm=N)
    cfg["pin"]=identity(cfg)
    return cfg,frames


def burst(t, execute, depth, retain):
    """No copies, checks, collective barriers or allocator queries between calls."""
    slots = [None]*(BURST if retain else 1)
    pending = []
    start,end = t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True)
    start.record()
    for i in range(BURST):
        if len(pending)==depth:
            pending[0].synchronize()
            pending.pop(0)
        out = execute()
        ready = t.npu.Event()
        ready.record()
        pending.append(ready)
        if retain or i==BURST-1:
            slots[i if retain else 0]=out
        del out
    end.record()
    end.synchronize()
    return slots,start.elapsed_time(end)


def test_frame(t,dist,d,stream,norm):
    n = len(d["x"])
    k = ((n+23)//24)*12
    device = d["x"].device
    order = control.indices(t,device,n,k)
    result = dict(cut=k,trace={},samples=[])

    def ar(y):
        dist.all_reduce(y)
        return y

    def sample(arm,retain):
        implementation = control if arm=="weave1" else lean
        def call():
            return implementation.compute(t,d,ar,norm,order,k,stream)
        dist.barrier()
        t.npu.synchronize()
        t.npu.reset_peak_memory_stats()
        base = t.npu.memory_allocated()
        saved,ms = burst(t,call,2 if arm=="select2" else 1,retain)
        peak = t.npu.max_memory_allocated()-base
        # Finiteness and bit equality are against the original service dumps.
        bad = [runner.failed(t,x,d,FIELDS) for x in saved]
        del saved
        flag = t.tensor([int(not any(bad))],dtype=t.int32,device=device)
        accepted = int(ar(flag).item())==4
        return dict(burst_ms=ms,base=base,peak=peak,failed=bad),accepted

    for arm in ARMS:
        result["trace"][arm],ok = sample(arm,True)
        if not ok:
            return result
    for i in range(N):
        row = dict(order=sequence(i),values={})
        result["samples"].append(row)
        for arm in row["order"]:
            row["values"][arm],ok = sample(arm,False)
            if not ok:
                return result
    result["complete"]=True
    return result


def valid(x,count):
    check(x["failed"]==[[] for _ in range(count)] and type(x["peak"]) is int and x["peak"]>0
          and type(x["base"]) is int and x["base"]>0 and type(x["burst_ms"]) in (int,float)
          and isfinite(x["burst_ms"]) and x["burst_ms"]>0,"invalid burst")


def summarize(geometry,workers):
    step,layer,n = geometry
    check(len(workers)==4,"ranks")
    for w in workers:
        check((w["step"],w["layer"],w["rows"])==geometry and w["cut"]==((n+23)//24)*12
              and w.get("complete") is True and set(w["trace"])==set(ARMS)
              and len(w["samples"])==N,"frame or coverage")
        for a in ARMS:
            valid(w["trace"][a],BURST)
    times = {a:[] for a in ARMS}
    peaks = {a:[] for a in ARMS}
    for i,rows in enumerate(zip(*(w["samples"] for w in workers))):
        for row in rows:
            check(row["order"]==sequence(i) and set(row["values"])==set(ARMS),"arm order")
        for a in ARMS:
            samples = [row["values"][a] for row in rows]
            for x in samples:
                valid(x,1)
            if i>=WARM:
                times[a].append(max(x["burst_ms"] for x in samples))
                peaks[a].append(max(x["peak"] for x in samples))
    arms = {}
    for a in ARMS:
        arms[a] = dict(median_ms=median(times[a])/BURST,median_burst_ms=median(times[a]),
                       peak_bytes=max(peaks[a]),retained_peak_bytes=max(w["trace"][a]["peak"] for w in workers))
    comparisons = {}
    for a,b in (("weave1","select1"),("select1","select2"),("weave1","select2")):
        saved = [(x-y)/BURST for x,y in zip(times[a],times[b])]
        comparisons[b+"_vs_"+a] = dict(paired_ms_saved=median(saved),wins=sum(x>0 for x in saved),
              median_time_reduction_pct=100*(1-median(times[b])/median(times[a])),
              peak_bytes_saved=max(peaks[a])-max(peaks[b]))
    return dict(step=step,layer=layer,rows=n,arms=arms,comparisons=comparisons)


def audit(root,out):
    cfg,_ = plan(root)
    check(read(out.parent/"exit_code")==0,"owner exit")
    runner.tw_inputs.private(out)
    paths = [out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(not p.is_symlink() for p in paths),"output files")
    reports = [read(p) for p in paths]
    for i,r in enumerate(reports):
        check((r["rank"],r["physical"])==(i,i+2) and r["config"]==cfg
              and len(r["frames"])==len(runner.FRAMES),"rank or source mismatch")
    rows = [summarize(g,[r["frames"][i] for r in reports]) for i,g in enumerate(runner.FRAMES)]
    count = len(rows)*4*len(ARMS)*len(FIELDS)
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,model_claim=False,
                retained_bf16_checks=count*BURST,timed_tail_bf16_checks=count*N,
                exact_output_checks=count*(BURST+N))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    a=p.parse_args()
    if a.out is None and a.pin is None:
        obj=plan(a.candidate)[0] if a.results is None else audit(a.candidate,a.results)
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
    else:
        check(a.out is not None and a.pin and not a.results,"invalid mode")
        runner.plan=plan
        runner.test_frame=test_frame
        runner.run(a.candidate,a.out,a.pin)
