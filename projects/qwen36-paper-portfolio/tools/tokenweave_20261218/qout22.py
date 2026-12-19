"""Q32 internal projection replay only. No serving changes.

Place qout22.py, qout22.sh, depth_replay.py and depth_owner.sh together.
Use the same Q38_TW_LIB, Q38_FFN_LIB, Q38_VARIANT and candidate as ALT22.
Plan: python3 -B qout22.py "$C". Run qout22.sh only as a MAIN TP4 payload
with arguments runtime, C, pin, Q38_TW_LIB, Q38_FFN_LIB, Q38_VARIANT.
Audit: python3 -B qout22.py "$C" "$owner/results" after owner exit and
SHA256SUMS verification. Raw addresses are confined to private rank files.

VTC-style destination mapping: the unchanged three GEMMs either populate
three separate outputs, or write disjoint rows of the existing packed ABI.
A direct output address cannot rule out internal backend temporaries.
"""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import time

import depth_replay as base
from depth_replay import runner, check, sha, identity, read, BURST, WARM, PAIRS, N, FIELDS


HERE = Path(__file__).resolve().parent
DEPTH = "fa22992e807192a96f3af5a83443f6f5500e1d6589859ec098eaf3a03e5fdc9d"
ALT = "8b868c02348c3b11c73c0f23a90ad252e7f132e0cb7b7fb6e851201d28fed24c"
CORE = "bb5a966e8f73514189bb654124d3f8f33653ac382bca25b27009bd9e0a8b258d"
ARMS = ("alt22","separate","direct")
ORDERS = list(permutations(ARMS))


def sequence(i):
    return list(ORDERS[(i-WARM)%len(ORDERS)])


def cut(n):
    unit = 384 if n>=1152 else 12
    return (n+3*unit//2)//(3*unit)*unit


# Both mm arms use the same transpose view, call signature and pointer
# guards. No contiguous weight copy, padding, stream transfer or retry.
OUT = '''            width = d["wq"].shape[0]
            rows = len(select)
            __DESTINATION__
            ptr = dst.data_ptr()
            try:
                q = t.mm(h["value"], d["wq"].t(), out=dst)
            except Exception as exc:
                raise RuntimeError("required torch.mm(out=) failed, no fallback") from exc
            if (q is not dst or q.data_ptr()!=ptr or not q.is_contiguous()
                    or q.shape!=(rows,width) or q.dtype!=t.bfloat16):
                raise RuntimeError("mm.out changed destination or output ABI")
            log = d.get("_qout_addresses")
            if log is not None:
                log.append([i,rows,width,q.untyped_storage().data_ptr(),
                            q.storage_offset(),ptr,q.data_ptr(),q.element_size()])
            del dst
'''


def render(source,arm):
    check(sha256(source).hexdigest()==CORE and arm in ARMS,"unapproved ALT22 core or arm")
    if arm=="alt22":
        return source
    text = source.decode("utf-8")
    if arm=="direct":
        dest = '''if i == 0:
                q_buffer = t.empty((n,width),dtype=t.bfloat16,device=h["value"].device)
            dst = q_buffer.narrow(0,i*k,rows)'''
        before = '                packed = t.cat([piece[name] for piece in pending])'
        after = '''                if key=="q":
                    packed = q_buffer
                    del q_buffer
                else:
                    packed = t.cat([piece[name] for piece in pending])'''
        check(text.count(before)==1,"Q concatenation anchor")
        text = text.replace(before,after)
    else:
        dest = 'dst = t.empty((rows,width),dtype=t.bfloat16,device=h["value"].device)'
    anchor = '            q = linear(h["value"], d["wq"])\n'
    check(text.count(anchor)==1,"Q projection anchor")
    output = text.replace(anchor,OUT.replace("__DESTINATION__",dest)).encode("utf-8")
    compile(output,"<qout22."+arm+">","exec")
    return output


def variants():
    folder = Path(os.environ["Q38_VARIANT"]).resolve(strict=True).parent/"tw22alt"
    manifest = folder/"LEAN_VARIANT.json"
    check(not folder.is_symlink() and not manifest.is_symlink() and sha(manifest)==ALT,
          "ALT22 deployment drift")
    doc = read(manifest)
    pins = doc["files"]
    check(doc["alt_base"]==base.VARIANT_PIN and doc["tri21_gdn"] is False
          and doc["measure_host_depth"]==2 and doc["internal_residual_edges"]==62
          and pins["tw_stream.py"]==sha(base.control.__file__) and pins["tw_lean.py"]==CORE,
          "wrong ALT22 module")
    for name,pin in pins.items():
        path = folder/name
        check(not path.is_symlink() and path.is_file() and sha(path)==pin,"drift "+name)
    raw = (folder/"tw_lean.py").read_bytes()
    programs,hashes = {},{}
    for arm in ARMS:
        source = render(raw,arm)
        scope = {"__file__":str(folder/"tw_lean.py"),"__name__":"qout22_"+arm}
        exec(compile(source,"<qout22."+arm+">","exec"),scope)
        check(scope["RESTORE"]=="select" and scope["reference"] is base.control,"wrong reference")
        programs[arm] = scope
        hashes[arm] = sha256(source).hexdigest()
    check(hashes["alt22"]==CORE and len(set(hashes.values()))==3,"arm identity")
    return programs,hashes


def plan(root,rank=None):
    prev,frames = base.plan(root,rank)
    check(Path(base.__file__).resolve()==HERE/"depth_replay.py" and
          prev["sources"]["depth_replay.py"]==DEPTH and (BURST,WARM,PAIRS,N)==(6,2,12,14),
          "wrong protocol")
    _,hashes = variants()
    sources = {**prev["sources"],**{k:sha(HERE/k) for k in ("qout22.py","qout22.sh")}}
    cfg = dict(prev,sources=sources,alt22_deployment=ALT,arms=list(ARMS),compute_sha256=hashes,
               host_depth=2,residual_boundary="same_three_internal_chunks",
               timed_order=[sequence(i) for i in range(WARM,N)],
               address_scope="retained_bursts_both_mm_arms",model_claim=False)
    cfg.pop("pin")
    cfg["pin"] = identity(cfg)
    return cfg,frames


def addresses(log,arm,n,width):
    """Check all six triples separately. Reuse across sequential calls is allowed."""
    check(arm in ARMS[1:] and len(log)==BURST*3,"output address coverage")
    k = cut(n)
    for j in range(0,len(log),3):
        triple = log[j:j+3]
        ranges = []
        for i,rec in enumerate(triple):
            check(len(rec)==8 and all(type(x) is int for x in rec),"malformed output receipt")
            piece,rows,cols,base_ptr,offset,before,after,element = rec
            expected = i*k*width if arm=="direct" else 0
            check(piece==i and rows==(k if i<2 else n-2*k) and cols==width and
                  element==2 and base_ptr>0 and offset==expected and
                  before==after==base_ptr+offset*2,"output address mismatch")
            ranges.append((after,after+rows*width*2))
        if arm=="direct":
            check(len({x[3] for x in triple})==1 and ranges[0][1]==ranges[1][0]
                  and ranges[1][1]==ranges[2][0],"not a single packed destination")
        else:
            ranges.sort()
            check(all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:])),"separate outputs overlap")


def test_frame(t,dist,d,stream,norm):
    n,width = d["q"].shape
    k = cut(n)
    device = d["x"].device
    programs,hashes = variants()
    idx,inv = order = programs["alt22"]["indices"](t,device,n,k)
    t.npu.synchronize()
    try:
        with t.npu.stream(stream):
            chunks = tuple(t.index_select(d["res"],0,sel) for sel in
                           (idx[:k],idx[k:2*k],idx[2*k:]))
    finally:
        t.npu.synchronize()
    # Each source defines its own opaque edge type. All share the same
    # actual independent buffers on the same communication stream.
    by_arm = {arm:dict(d,res=p["ResidualPieces"](chunks,stream,order,k),
                       packed_in=True,packed_out=True) for arm,p in programs.items()}
    result = dict(cut=k,projection_width=width,compute_sha256=hashes,
                  trace={},addresses={},samples=[])

    def ar(y):
        dist.all_reduce(y)
        return y

    def sample(arm,retain):
        fn = programs[arm]["compute"]
        inputs = by_arm[arm]
        if retain and arm!="alt22":
            inputs = dict(inputs,_qout_addresses=[])
        def call():
            return fn(t,inputs,ar,norm,order,k,stream)
        dist.barrier()
        t.npu.synchronize()
        t.npu.reset_peak_memory_stats()
        start = t.npu.memory_allocated()
        stamp = time.perf_counter_ns()
        saved,ms = base.burst(t,call,2,retain)
        wall = (time.perf_counter_ns()-stamp)*1e-6
        peak = t.npu.max_memory_allocated()-start
        if retain and arm!="alt22":
            log = inputs["_qout_addresses"]
            addresses(log,arm,n,width)
            result["addresses"][arm] = log
        failed = []
        for out in saved:
            res = programs[arm]["logical_residual"](t,out["res2"],stream,order,k)
            failed.append(runner.failed(t,dict(out,res2=res),d,FIELDS))
        del saved,out,res
        flag = t.tensor([int(not any(failed))],dtype=t.int32,device=device)
        accepted = int(ar(flag).item())==4
        return dict(burst_ms=ms,wall_ms=wall,base=start,peak=peak,failed=failed),accepted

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
    result["complete"] = True
    return result


def compare(times,reference,candidate):
    out = {}
    for key,prefix in (("burst_ms",""),("wall_ms","wall_")):
        a,b = times[reference][key],times[candidate][key]
        saved = [x-y for x,y in zip(a,b)]
        first = [sequence(i).index(reference)<sequence(i).index(candidate) for i in range(WARM,N)]
        out.update({prefix+"wins":sum(x>0 for x in saved),
                    "paired_"+prefix+"ms_saved":median(saved),
                    prefix+"time_reduction_pct":100*(1-median(b)/median(a)),
                    prefix+"saved_reference_first_ms":median(x for x,r in zip(saved,first) if r),
                    prefix+"saved_candidate_first_ms":median(x for x,r in zip(saved,first) if not r)})
    out["peak_bytes_saved"] = max(times[reference]["peak"])-max(times[candidate]["peak"])
    return out


def summarize(geom,workers,hashes):
    step,layer,n = geom
    width = runner.tw_inputs.shapes(n,layer)["q"][1]
    check(len(workers)==4,"rank coverage")
    for w in workers:
        check((w["step"],w["layer"],w["rows"],w["cut"])==(step,layer,n,cut(n)) and
              w["projection_width"]==width and w.get("complete") is True
              and w["compute_sha256"]==hashes and set(w["trace"])==set(ARMS)
              and len(w["samples"])==N and set(w["addresses"])==set(ARMS[1:]),"frame identity")
        for arm in ARMS[1:]:
            addresses(w["addresses"][arm],arm,n,width)
        for i,sample in enumerate(w["samples"]):
            check(sample["order"]==sequence(i) and set(sample["values"])==set(ARMS),"arm order")
        for count,values in [(BURST,w["trace"])]+[(1,x["values"]) for x in w["samples"]]:
            for x in values.values():
                base.valid(x,count)
                check(type(x["wall_ms"]) in (int,float) and isfinite(x["wall_ms"])
                      and x["wall_ms"]>0,"invalid wall timing")
    times,arms = {},{}
    for arm in ARMS:
        perf = {key:[max(w["samples"][i]["values"][arm][key] for w in workers)/divisor
                     for i in range(WARM,N)]
                for key,divisor in (("burst_ms",BURST),("wall_ms",BURST),("peak",1))}
        times[arm] = perf
        arms[arm] = dict(median_ms=median(perf["burst_ms"]),median_wall_ms=median(perf["wall_ms"]),
                         peak_bytes=int(max(perf["peak"])),
                         retained_peak_bytes=max(w["trace"][arm]["peak"] for w in workers))
    pairs = {b+"_vs_"+a:compare(times,a,b) for a,b in
             (("alt22","separate"),("alt22","direct"),("separate","direct"))}
    return dict(step=step,layer=layer,rows=n,projection_width=width,arms=arms,comparisons=pairs,
                address_checks=4*2*BURST*3)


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
    rows = [summarize(g,[r["frames"][i] for r in reports],cfg["compute_sha256"])
            for i,g in enumerate(runner.FRAMES)]
    count = len(rows)*4*len(ARMS)*len(FIELDS)
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,model_claim=False,
                retained_bf16_checks=count*BURST,timed_tail_bf16_checks=count*N,
                exact_output_checks=count*(BURST+N),address_checks=sum(r["address_checks"] for r in rows))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    args = p.parse_args()
    if args.out is None and args.pin is None:
        obj = plan(args.candidate)[0] if args.results is None else audit(args.candidate,args.results)
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
    else:
        check(args.out is not None and args.pin and not args.results,"invalid mode")
        runner.plan = plan
        runner.test_frame = test_frame
        runner.run(args.candidate,args.out,args.pin)
