"""HyperParallel-MoE §§4.2–4.5 activation overlap on four sealed Q32 frames.

Measure the original three-piece SwiGLU windows first. Only if they justify
it, compare A (original), C (serial reorder), B (same reorder, side stream).
No new operators, serving path, input export, routing, or formal model claim.
Plan/audit and MAIN arguments follow xy23.py.
"""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from math import isfinite
from pathlib import Path
from statistics import median
import time
from types import FunctionType, ModuleType, SimpleNamespace

import xy23 as xy
from xy23 import base, runner, check, sha, identity, HERE, BURST, FIELDS, FRAMES, N, WARM

ARMS = ("A", "C", "B")
ORDERS = list(permutations(ARMS))
LIMIT_NS = 261000
SIZES = (2304, 2688)
PINS = {
    "xy23.py":"0456dc00bab696b87c0c416524706bb72e7d4c20fd1a865898dbc7a15b38200a",
    "xy23_owner.sh":"80823130c26852da2a27d4f7f9051bb5dedf25144e2691ea4732d4a1a97e6c38",
}
ALL_FIELDS = ("o","ar1","norm1","res1","up","act","down","ar2","norm2","res2","q")

# No changes to the first three reductions or to the Q / residual path.
# Two U buffers at most. Enqueue D in piece order so the second set of
# reductions still sees precisely the same calls, shapes, and row order.
MLP = '''        for kind, i in (("U",0),("U",1),("D",0),("U",2),("D",1),("D",2)):
            if kind == "U":
                h = acquire(i)
                h["up"] = linear(h["value"], d["wup"])
                if vector is not None:
                    ready = record()
                    with t.npu.stream(vector):
                        vector.wait_event(ready)
                        h["act"] = t.ops.npu.npu_swiglu(h["up"])
                        h["activated"] = record()
                continue
            h = pending[i]
            if vector is None:
                h["act"] = t.ops.npu.npu_swiglu(h["up"])
            else:
                main.wait_event(h.pop("activated"))
            del h["up"]
            a = linear(h["act"], d["wd"])
            if vector is not None:
                consumed = record()
                with t.npu.stream(vector):
                    vector.wait_event(consumed)
            del h["act"]
            enqueue(i, "2", a, h["residual"])
            del a
'''
CLEANUP = '''    except Exception:
        if vector is not None:
            # Join work launched before the exception. Keep pending live
            # through both waits, including an incomplete U/S/D handoff.
            with t.npu.stream(vector):
                vector_tail = record()
            main.wait_event(vector_tail)
            main_tail = record()
            with t.npu.stream(vector):
                vector.wait_event(main_tail)
'''


def sequence(i):
    return list(ORDERS[(i-WARM) % len(ORDERS)])


def transformed(control):
    source = Path(control.__file__).read_bytes()
    check(sha256(source).hexdigest()==xy.LEAN, "ALT source drift")
    text = source.decode("utf-8")
    lo = '        for i in range(3):\n            h = acquire(i)'
    hi = '        for i, select in enumerate(selectors):\n            h = acquire(i)'
    check(all(text.count(v)==1 for v in (lo,hi,'    except Exception:\n','profile=None):')),
          "FFN anchor drift")
    left,right = text.index(lo),text.index(hi)
    check(left < right and text[left:right].count('enqueue(i, "2"')==1, "wrong FFN span")
    text = (text[:left]+MLP+text[right:]).replace('profile=None):','profile=None, *, vector=None):')
    text = text.replace('    except Exception:\n', CLEANUP)
    flow = ModuleType("hyper24_lean")
    exec(compile(text,"<hyper24>","exec"),vars(flow))
    check(flow.reference is control.reference and flow.RESTORE=="select","candidate binding")
    return flow,sha256(text.encode()).hexdigest()


def plan(root,rank=None):
    check(Path(xy.__file__).resolve()==HERE/"xy23.py" and Path(__file__).resolve()==HERE/"hyper24.py",
          "replay import path")
    for name,pin in PINS.items():
        check(sha(HERE/name)==pin,"source drift "+name)
    prev,frames = xy.plan(root,rank)
    check(tuple(runner.tw_stream.FIELDS)==ALL_FIELDS and (N,WARM,BURST)==(14,2,6),
          "changed capture protocol")
    _,pin = transformed(xy.deployed())
    layouts = {n:x["A"] for n,x in prev["layouts"].items()}
    check({d["k"] for d in layouts.values()}==set(SIZES),"screen groups")
    cfg = dict(prev,stage="swiglu_budget_then_overlap",arms=list(ARMS),
               order=[sequence(i) for i in range(N)],layouts=layouts,ffn_sha256=pin,
               full_fields=list(ALL_FIELDS),probe=dict(k=list(SIZES),min_ns=LIMIT_NS,
               warm=WARM,samples=N-WARM,gate="any group median of slowest rank triplets"),
               serving_hook_tested=False,recurrence_tested=False)
    cfg["sources"].update({f:sha(HERE/f) for f in ("hyper24.py","hyper24_owner.sh")})
    cfg.pop("pin")
    cfg["pin"] = identity(cfg)
    return cfg,frames


def budget(totals):
    """Four frame vectors, one slowest-rank sum per call. Integer ns on the wire."""
    check(len(totals)==len(FRAMES),"budget coverage")
    groups = {k:[] for k in SIZES}
    for (_,_,n),times in zip(FRAMES,totals):
        check(len(times)==N and all(type(x) is int and 0<x<2**31 for x in times),"invalid window")
        groups[xy.tri21_flow.width(n)].append(median(times[WARM:]))
    values = {str(k):median(rows) for k,rows in groups.items()}
    return dict(group_median_ns=values,threshold_ns=LIMIT_NS,run_pairs=max(values.values())>=LIMIT_NS)


class Proxy:
    def __init__(self,source,**kwargs):
        self._source = source
        vars(self).update(kwargs)

    def __getattr__(self,key):
        return getattr(self._source,key)


def invoke(flow,t,args,vector):
    if vector is None:
        return flow.compute(t,*args)
    return flow.compute(t,*args,vector=vector)


def preload(t,dist,d,stream,norm,ctrl,layout):
    state,order,k = xy.prepare(t,d,stream,ctrl,layout)
    def ar(y):
        dist.all_reduce(y)
        return y
    def accept(bad):
        flag = t.tensor([int(not bad)],dtype=t.int32,device=d["x"].device)
        return int(ar(flag).item())==4
    return (state,ar,norm,order,k,stream),accept


def logical(t,flow,args,out):
    _,_,_,order,k,stream = args
    return dict(out,res2=flow.logical_residual(t,out["res2"],stream,order,k))


def screen(t,dist,d,stream,norm,layout):
    """Only add same-stream timing events around unmodified A activations."""
    flow = xy.deployed()
    args,accept = preload(t,dist,d,stream,norm,flow,layout)
    result = dict(phase="budget",layout=layout,trace={},samples=[])
    marks = []
    def swiglu(x):
        a,b = t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True)
        a.record()
        y = t.ops.npu.npu_swiglu(x)
        b.record()
        marks.append((len(x),a,b))
        return y
    proxy = Proxy(t,ops=SimpleNamespace(npu=SimpleNamespace(npu_swiglu=swiglu)))
    for i in range(N):
        marks.clear()
        dist.barrier()
        t.npu.synchronize()
        out = flow.compute(proxy,*args)
        t.npu.synchronize()
        check([n for n,_,_ in marks]==layout["pieces"],"missing activation")
        values = [round(a.elapsed_time(b)*1e6) for _,a,b in marks]
        check(all(0<x<500000000 for x in values),"invalid activation timing")
        bad = runner.failed(t,logical(t,flow,args,out),d,FIELDS)
        del out
        result["samples"].append(dict(ns=values,failed=bad))
        if not accept(bad):
            return result
    rank_times = t.tensor([sum(r["ns"]) for r in result["samples"]],dtype=t.int32,device=d["x"].device)
    dist.all_reduce(rank_times,op=dist.ReduceOp.MAX)
    result.update(worst_ns=rank_times.cpu().tolist(),complete=True)
    return result


def trace(t,flow,args,vector,d):
    """Single untimed checked call. Keep all intermediate tensors until joined."""
    state,ar,norm,order,k,stream = args
    fields = {key:[] for key in ALL_FIELDS if key not in FIELDS}
    def linear(x,w):
        key = next(v for v in ("wo","wup","wd","wq") if w is d[v])
        y = t.nn.functional.linear(x,w)
        if key!="wq":
            fields[{"wo":"o","wup":"up","wd":"down"}[key]].append(y)
        return y
    def activation(x):
        y = t.ops.npu.npu_swiglu(x)
        fields["act"].append(y)
        return y
    def checked_ar(x):
        # The in-place collective must not overwrite the pre-reduction witness.
        y = ar(x.clone())
        fields["ar1" if len(fields["ar1"])<3 else "ar2"].append(y)
        return y
    def checked_norm(y,r,w):
        z,v = norm(y,r,w)
        if w is d["w1"]:
            fields["norm1"].append(z)
            fields["res1"].append(v)
        return z,v
    proxy = Proxy(t,nn=SimpleNamespace(functional=SimpleNamespace(linear=linear)),
                  ops=SimpleNamespace(npu=SimpleNamespace(npu_swiglu=activation)))
    out = invoke(flow,proxy,(state,checked_ar,checked_norm,order,k,stream),vector)
    t.npu.synchronize()
    ref = logical(t,flow,args,out)
    for name,parts in fields.items():
        check([len(p) for p in parts]==[k,k,len(order[0])-2*k],"trace pieces "+name)
        ref[name] = t.index_select(t.cat(parts),0,order[1])
    errors = runner.failed(t,ref,d,ALL_FIELDS)
    t.npu.synchronize()
    return errors


def measure(t,dist,d,stream,norm,layout):
    ctrl = xy.deployed()
    other,pin = transformed(ctrl)
    vector = t.npu.Stream()
    check(vector!=stream and vector!=t.npu.current_stream(),"stream collision")
    flows = {"A":ctrl,"C":other,"B":other}
    inputs = {a:preload(t,dist,d,stream,norm,f,layout) for a,f in flows.items()}
    result = dict(phase="compare",layout=layout,compute_sha256=xy.LEAN,ffn_sha256=pin,
                  full={},trace={},samples=[])

    def sample(arm,retain):
        args,accept = inputs[arm]
        flow = flows[arm]
        side = vector if arm=="B" else None
        def call():
            return invoke(flow,t,args,side)
        dist.barrier()
        t.npu.synchronize()
        t.npu.reset_peak_memory_stats()
        start = t.npu.memory_allocated()
        stamp = time.perf_counter_ns()
        saved,ms = base.burst(t,call,2,retain)
        wall = (time.perf_counter_ns()-stamp)*1e-6
        peak = t.npu.max_memory_allocated()-start
        bad = [runner.failed(t,logical(t,flow,args,obj),d,FIELDS) for obj in saved]
        return dict(burst_ms=ms,wall_ms=wall,base=start,peak=peak,failed=bad),accept(any(bad))

    for arm in ARMS:
        args,accept = inputs[arm]
        bad = trace(t,flows[arm],args,vector if arm=="B" else None,d)
        result["full"][arm] = bad
        if not accept(bad):
            return result
    for i in range(-1,N):
        record = result["trace"] if i<0 else {}
        order = list(ARMS) if i<0 else sequence(i)
        if i>=0:
            result["samples"].append(dict(order=order,values=record))
        for arm in order:
            record[arm],ok = sample(arm,i<0)
            if not ok:
                return result
    result["complete"] = True
    return result


class Session:
    """Let the pinned runner own HCCL startup, environment, loads and receipts.

    Its pre-run environment inspections see just the four immutable frames.
    The second pass is enabled only after the fourth all-rank budget observation.
    """
    def __init__(self,root,rank):
        self.cfg,self.frames = plan(root,rank)
        self.windows = []

    def __getitem__(self,index):
        return self.frames[index]

    def __iter__(self):
        yield from self.frames
        if len(self.windows)==4 and budget(self.windows)["run_pairs"]:
            yield from self.frames

    def execute(self,t,dist,d,stream,norm):
        layout = self.cfg["layouts"][str(len(d["x"]))]
        if len(self.windows)<4:
            check(len(d["x"])==FRAMES[len(self.windows)][2],"screen frame order")
            result = screen(t,dist,d,stream,norm,layout)
            if result.get("complete"):
                self.windows.append(result["worst_ns"])
            return result
        check(budget(self.windows)["run_pairs"],"measurement under budget")
        return measure(t,dist,d,stream,norm,layout)


def run(root,out,pin):
    session = None
    def configure(root,rank):
        nonlocal session
        session = Session(root,rank)
        return session.cfg,session
    def step(*args):
        return session.execute(*args)
    FunctionType(runner.run.__code__,dict(vars(runner),plan=configure,test_frame=step))(root,out,pin)


def audit_windows(workers,layout):
    totals = []
    for row in workers:
        check(row["phase"]=="budget" and row["layout"]==layout and row.get("complete") is True
              and len(row["samples"])==N and row["trace"]=={},"budget frame drift")
        times = []
        for sample in row["samples"]:
            ns = sample["ns"]
            check(sample["failed"]==[] and len(ns)==3 and all(type(x) is int and 0<x<500000000 for x in ns),
                  "invalid activation event")
            times.append(sum(ns))
        totals.append(times)
    worst = list(map(max,zip(*totals)))
    check(all(w["worst_ns"]==worst for w in workers),"rank budget conflict")
    return worst


def comparison(workers,a,b):
    # Balance the two possible relative orders for each pair before using
    # XY23's median / wins / both-orders checks. Preserve original indices.
    first,second = [],[]
    for i in range(WARM,N):
        order = sequence(i)
        (first if order.index(a)<order.index(b) else second).append(i)
    check(len(first)==len(second)==6,"comparison imbalance")
    indices = [i for pair in zip(first,second) for i in pair]
    def worst(i,arm,key):
        return max(w["samples"][i]["values"][arm][key] for w in workers)
    def clock(field):
        result = xy.compare([[worst(i,arm,field)/BURST for i in indices] for arm in (a,b)])
        result["median_ms"] = {a:result["median_ms"]["A"],b:result["median_ms"]["B"]}
        old = result["paired_ms_saved_by_order"]
        result["paired_ms_saved_by_order"] = {a+b:old["AB"],b+a:old["BA"]}
        return result
    device,wall = clock("burst_ms"),clock("wall_ms")
    peaks = {arm:max(worst(i,arm,"peak") for i in indices) for arm in (a,b)}
    retained = {arm:max(w["trace"][arm]["peak"] for w in workers) for arm in (a,b)}
    return dict(control=a,candidate=b,sample_indices=indices,device=device,wall=wall,
                regular_peak_bytes=peaks,retained_peak_bytes=retained,
                peak_bytes_saved=peaks[a]-peaks[b],
                promising=device["promising"] and wall["promising"] and peaks[b]<=peaks[a])


def summarize(workers,layout,pin):
    for w in workers:
        check(w["phase"]=="compare" and w["layout"]==layout and w["compute_sha256"]==xy.LEAN
              and w["ffn_sha256"]==pin and w.get("complete") is True and len(w["samples"])==N
              and w["full"]=={a:[] for a in ARMS},"comparison binding or intermediate mismatch")
        for i,row in enumerate([dict(order=list(ARMS),values=w["trace"])]+w["samples"],-1):
            check(row["order"]==(list(ARMS) if i<0 else sequence(i))
                  and set(row["values"])==set(ARMS),"arm order or coverage")
            for obs in row["values"].values():
                base.valid(obs,BURST if i<0 else 1)
                ms = obs["wall_ms"]
                check(type(ms) in (float,int) and isfinite(ms) and ms>0,"invalid wall timing")
    pairs = {b+"_vs_"+a:comparison(workers,a,b) for a,b in (("A","B"),("C","B"),("A","C"))}
    return dict(pairs=pairs,candidate_for_holdout=all(pairs[k]["promising"] for k in ("B_vs_A","B_vs_C")))


def audit(root,out,pin):
    cfg,_ = plan(root)
    check(cfg["pin"]==pin,"plan changed")
    runner.tw_inputs.private(out)
    check((out.parent/"exit_code").read_text().strip()=="0","owner exit")
    paths = [out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(p.is_file() and not p.is_symlink() for p in paths),
          "output files")
    reports = [xy.read(p) for p in paths]
    for i,r in enumerate(reports):
        check((r["rank"],r["physical"])==(i,i+2) and r["config"]==cfg
              and len(r["frames"])>=4,"rank or source mismatch")
    def group(j,g):
        rows = [r["frames"][j] for r in reports]
        check(all((r["step"],r["layer"],r["rows"])==g for r in rows),"frame order")
        return rows
    totals,rows = [],[]
    for j,g in enumerate(FRAMES):
        step,layer,n = g
        layout = cfg["layouts"][str(n)]
        ns = audit_windows(group(j,g),layout)
        totals.append(ns)
        rows.append(dict(step=step,layer=layer,rows=n,layout=layout,swiglu_ms=median(ns[WARM:])/1e6))
    decision = budget(totals)
    run_pairs = decision["run_pairs"]
    check(all(len(r["frames"])==(8 if run_pairs else 4) for r in reports),"phase coverage")
    if run_pairs:
        for j,g in enumerate(FRAMES):
            rows[j].update(summarize(group(j+4,g),rows[j]["layout"],cfg["ffn_sha256"]))
    count = len(FRAMES)*4*len(ARMS)*int(run_pairs)
    screen_checks = len(FRAMES)*4*N*len(FIELDS)
    full_checks = count*len(ALL_FIELDS)
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,budget=decision,
                budget_bf16_checks=screen_checks,full_bf16_checks=full_checks,
                retained_bf16_checks=count*len(FIELDS)*BURST,timed_tail_bf16_checks=count*len(FIELDS)*N,
                exact_output_checks=screen_checks+full_checks+count*len(FIELDS)*(BURST+N),
                holdout_required=True,holdout_complete=False,model_claim=False,online_policy_changed=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    args = p.parse_args()
    if args.out:
        check(args.pin and not args.results,"run requires a frozen plan")
        run(args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj = audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
