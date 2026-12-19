"""ALT residual-layout experiment on four frozen, stateless TP4 projection frames.

Run like depth_replay.py with the same Q38_VARIANT, Q38_FFN_LIB and Q38_TW_LIB.
The only compared edge is packed residual input to packed residual output.
Neither arm moves Attention, GDN state, normalised output or Q to a new layout.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import depth_replay as base
from depth_replay import runner, check, sha, identity, read, BURST, WARM, PAIRS, N, FIELDS

HERE = Path(__file__).resolve().parent
DEPTH_PIN = "fa22992e807192a96f3af5a83443f6f5500e1d6589859ec098eaf3a03e5fdc9d"
LEAN_PIN = "5fe1cccf33b1098af31cfbb355638db419fa12ed542772514043362afb7e8db0"
ARMS = ("restore_gather","packed_view")


def sequence(i):
    return list(ARMS if (i-WARM)%2==0 else ARMS[::-1])


def variants(lean):
    """Compile only the checked compute function against its original globals."""
    path = Path(lean.__file__)
    raw = path.read_bytes()
    check(not path.is_symlink() and hashlib.sha256(raw).hexdigest()==LEAN_PIN
          and lean.RESTORE=="select","not the frozen select module")
    source = raw.decode("utf-8")
    check(source.count("\ndef compute(")==1,"compute anchor")
    source = source[source.index("\ndef compute(")+1:]

    def edit(text,old,new):
        check(text.count(old)==1,"ALT source anchor "+old)
        return text.replace(old,new)

    # Identical handback for both arms. Norm and Q consume the original row
    # order. Residual two ends at cat, with its producer-stream fence intact.
    source = edit(source,"return reference.compute(t, d, ar, norm, order, k, stream, trace, profile)",
                  'raise ValueError("ALT needs a split non-trace call")')
    source = edit(source,'(("res2", "residual"), ("norm2", "value"), ("q", "q"))',
                  '(("norm2", "value"), ("q", "q"), ("res2", "residual"))')
    source = edit(source,"out[key] = t.index_select(packed, 0, inv)",
                  'out[key] = packed if key == "res2" else t.index_select(packed, 0, inv)')
    gather = 'r = t.index_select(d["res"], 0, select)'
    first = '        for i, select in enumerate(selectors):\n            x ='
    a = edit(source,first,'        native_res = t.index_select(d["res"], 0, inv)\n'+first)
    a = edit(a,gather,"r = t.index_select(native_res, 0, select)")
    a = edit(a,"            del a, r\n","            del a, r\n        del native_res\n")
    b = edit(source,gather,'r = d["res"].narrow(0, 0 if i == 0 else k, len(select))')
    modules,hashes = {},{}
    for arm,body in zip(ARMS,(a,b)):
        scope = dict(vars(lean))
        exec(compile(body,"<alt_edge."+arm+">","exec"),scope)
        modules[arm] = scope["compute"]
        hashes[arm] = hashlib.sha256(body.encode()).hexdigest()
    return modules,hashes


def plan(root,rank=None):
    prev,frames = base.plan(root,rank)
    check(Path(base.__file__).resolve()==HERE/"depth_replay.py"
          and prev["sources"]["depth_replay.py"]==DEPTH_PIN and prev["sources"]["tw_lean.py"]==LEAN_PIN
          and (BURST,WARM,PAIRS)==(6,2,12),"depth replay drift")
    _,hashes = variants(base.lean)
    cfg = dict(prev,arms=list(ARMS),compute_sha256=hashes,host_depth=2,
               residual_boundary="packed_in_to_packed_out",restored_in_timer=["norm2","q"],
               restore_after_timer=["res2"],model_claim=False)
    cfg.pop("pin")
    cfg["sources"] = {**prev["sources"],**{k:sha(HERE/k) for k in ("alt_edge.py","alt_owner.sh")}}
    cfg["pin"]=identity(cfg)
    return cfg,frames


def test_frame(t,dist,d,stream,norm):
    n = len(d["x"])
    k = ((n+23)//24)*12
    device = d["x"].device
    order = base.control.indices(t,device,n,k)
    idx,inv = order
    programs,_ = variants(base.lean)
    # Both arms begin after the previous residual cat. This one shared
    # prepack is outside all timers and included in both allocator bases.
    packed_in = t.index_select(d["res"],0,idx)
    check(packed_in.is_contiguous(),"packed input")
    inputs = dict(d,res=packed_in)
    result = dict(cut=k,trace={},samples=[])

    def ar(y):
        dist.all_reduce(y)
        return y

    def verify(out):
        check(out["res2"].is_contiguous(),"residual cat")
        restored = dict(out,res2=t.index_select(out["res2"],0,inv))
        return runner.failed(t,restored,d,FIELDS)

    def sample(arm,retain):
        fn = programs[arm]
        def call():
            return fn(t,inputs,ar,norm,order,k,stream)
        dist.barrier()
        t.npu.synchronize()
        t.npu.reset_peak_memory_stats()
        start = t.npu.memory_allocated()
        saved,ms = base.burst(t,call,2,retain)
        peak = t.npu.max_memory_allocated()-start
        bad = [verify(x) for x in saved]
        del saved
        flag = t.tensor([int(not any(bad))],dtype=t.int32,device=device)
        accepted = int(ar(flag).item())==4
        return dict(burst_ms=ms,base=start,peak=peak,failed=bad),accepted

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


def summarize(geometry,workers):
    step,layer,n = geometry
    check(len(workers)==4,"ranks")
    for w in workers:
        check((w["step"],w["layer"],w["rows"])==geometry and w["cut"]==((n+23)//24)*12
              and w.get("complete") is True and set(w["trace"])==set(ARMS)
              and len(w["samples"])==N,"frame or coverage")
        for a in ARMS:
            base.valid(w["trace"][a],BURST)
    times = {a:[] for a in ARMS}
    peaks = {a:[] for a in ARMS}
    for i,rows in enumerate(zip(*(w["samples"] for w in workers))):
        for row in rows:
            check(row["order"]==sequence(i) and set(row["values"])==set(ARMS),"arm order")
        for a in ARMS:
            samples = [row["values"][a] for row in rows]
            for x in samples:
                base.valid(x,1)
            if i>=WARM:
                times[a].append(max(x["burst_ms"] for x in samples))
                peaks[a].append(max(x["peak"] for x in samples))
    arms = {a:dict(median_ms=median(times[a])/BURST,median_burst_ms=median(times[a]),
                   peak_bytes=max(peaks[a]),retained_peak_bytes=max(w["trace"][a]["peak"] for w in workers))
            for a in ARMS}
    a,b = ARMS
    saved = [(x-y)/BURST for x,y in zip(times[a],times[b])]
    delta = dict(paired_ms_saved=median(saved),wins=sum(x>0 for x in saved),
                 median_time_reduction_pct=100*(1-median(times[b])/median(times[a])),
                 peak_bytes_saved=max(peaks[a])-max(peaks[b]))
    return dict(step=step,layer=layer,rows=n,arms=arms,comparisons={b+"_vs_"+a:delta})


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
