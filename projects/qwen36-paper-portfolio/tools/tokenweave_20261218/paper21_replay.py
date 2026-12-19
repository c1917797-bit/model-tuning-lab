"""TASO-inspired single-Q projection vs deployed ALT. Stateless TP4 replay."""
import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import time
from types import FunctionType

import alt_edge
import depth_replay as base
from depth_replay import runner, check, sha, identity, read, BURST, WARM, PAIRS, N, FIELDS
import paper21_flow as flow

HERE = Path(__file__).resolve().parent
ALT = "f57065e79ddd85a8240efa0fc5c4750b289fb376bae894c60bae2afa0c489a09"
EDGE = "c3acf825b1d1c919194003cde4ec35778398d65dd71e60bf1e312b8b286ca7d9"
ARMS = ("alt", "taso_q")


def sequence(i):
    return list(ARMS if (i - WARM) % 2 == 0 else ARMS[::-1])


def variants():
    # Keep the original loader unmodified. Tensor/rank/weight checks belong
    # to the same fixed depth-six deployment as the earlier ALT experiment.
    folder = Path(os.environ["Q38_VARIANT"]).resolve(strict=True).parent/"tw19altlive"
    manifest = folder/"LEAN_VARIANT.json"
    check(not folder.is_symlink() and not manifest.is_symlink()
          and sha(manifest) == ALT, "ALT deployment drift")
    doc = read(manifest)
    pins = doc["files"]
    check(doc["alt_base"] == base.VARIANT_PIN and doc["internal_residual_edges"] == 62
          and doc["measure_host_depth"] == 2 and doc["restore"] == "select"
          and pins["tw_stream.py"] == sha(base.control.__file__), "wrong ALT variant")
    for name,pin in pins.items():
        path = folder/name
        check(not path.is_symlink() and path.is_file() and sha(path) == pin, "drift " + name)
    raw = (folder/"tw_lean.py").read_bytes()
    programs, hashes = {}, {}
    for arm,source in zip(ARMS,(raw,flow.render(raw))):
        scope = {"__file__":str(folder/"tw_lean.py"), "__name__":"paper21_"+arm}
        exec(compile(source,"<"+arm+">","exec"),scope)
        check(scope["RESTORE"] == "select" and scope["reference"] is base.control, "wrong stream")
        programs[arm] = scope["compute"]
        hashes[arm] = sha256(source).hexdigest()
    check(hashes["alt"] == pins["tw_lean.py"] and len(set(hashes.values())) == 2, "arm identity")
    return programs,hashes


def plan(root,rank=None):
    prev,frames = base.plan(root,rank)
    check(Path(base.__file__).resolve() == HERE/"depth_replay.py"
          and prev["sources"]["depth_replay.py"] == alt_edge.DEPTH_PIN
          and Path(alt_edge.__file__).resolve() == HERE/"alt_edge.py"
          and sha(alt_edge.__file__) == EDGE
          and Path(flow.__file__).resolve() == HERE/"paper21_flow.py"
          and (BURST,WARM,PAIRS) == (6,2,12), "loader mismatch")
    _,hashes = variants()
    sources = {**prev["sources"], **{n:sha(HERE/n) for n in
                ("paper21_flow.py","paper21_owner.sh","paper21_replay.py","alt_edge.py")}}
    cfg = dict(prev, sources=sources, alt_deployment=ALT, arms=list(ARMS), host_depth=2,
               residual_boundary="packed_in_to_packed_out", compute_sha256=hashes,
               weights="shared_next_projection", timed_fields=["norm2","q","packed_res2"],
               model_claim=False)
    cfg.pop("pin")
    cfg["pin"] = identity(cfg)
    return cfg,frames


def test_frame(t,dist,d,stream,norm):
    n = len(d["x"])
    k = ((n+23)//24)*12
    device = d["x"].device
    idx,inv = order = base.control.indices(t,device,n,k)
    programs,hashes = variants()
    packed_in = t.index_select(d["res"],0,idx)
    check(packed_in.is_contiguous(), "packed input")
    inputs = dict(d, res=packed_in, packed_in=True, packed_out=True)
    result = dict(cut=k, trace={}, samples=[], compute_sha256=hashes)

    def ar(y):
        dist.all_reduce(y)
        return y

    def verify(out):
        check(out["res2"].is_contiguous(), "residual cat")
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
        stamp = time.perf_counter_ns()
        saved,ms = base.burst(t,call,2,retain)
        wall_ms = (time.perf_counter_ns()-stamp)*1e-6
        peak = t.npu.max_memory_allocated()-start
        bad = [verify(x) for x in saved]
        del saved
        flag = t.tensor([int(not any(bad))],dtype=t.int32,device=device)
        accepted = int(ar(flag).item())==4
        return dict(burst_ms=ms,wall_ms=wall_ms,base=start,peak=peak,failed=bad),accepted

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


def summarize(geom,workers,hashes):
    # Reuse the pinned ALT audit with isolated arm names. It verifies
    # all per-rank samples including order, identity, peak and bit checks.
    old = alt_edge.summarize
    inspect = FunctionType(old.__code__,dict(old.__globals__,ARMS=ARMS,sequence=sequence))
    row = inspect(geom,workers)
    for w in workers:
        check(w["compute_sha256"] == hashes, "frame implementation drift")
        for record in [w["trace"]] + [item["values"] for item in w["samples"]]:
            for value in record.values():
                ms = value["wall_ms"]
                check(type(ms) in (float,int) and isfinite(ms) and ms>0,"invalid wall timing")
    pairs = row["comparisons"]["taso_q_vs_alt"]
    costs = []
    for arm in ARMS:
        times = [max(w["samples"][i]["values"][arm]["wall_ms"] for w in workers)/BURST
                 for i in range(WARM,N)]
        costs.append(times)
        row["arms"][arm]["median_wall_ms"] = median(times)
    savings = [x-y for x,y in zip(*costs)]
    pairs.update(wall_wins=sum(d>0 for d in savings),paired_wall_ms_saved=median(savings))
    return row


def audit(root,out):
    cfg,_ = plan(root)
    check(read(out.parent/"exit_code")==0, "owner exit")
    runner.tw_inputs.private(out)
    paths = [out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(not p.is_symlink() for p in paths), "output files")
    reports = [read(p) for p in paths]
    for i,r in enumerate(reports):
        check((r["rank"],r["physical"])==(i,i+2) and r["config"]==cfg
              and len(r["frames"])==len(runner.FRAMES), "rank or source mismatch")
    rows = [summarize(g,[r["frames"][i] for r in reports],cfg["compute_sha256"])
            for i,g in enumerate(runner.FRAMES)]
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
        check(a.out is not None and a.pin and not a.results, "invalid mode")
        runner.plan=plan
        runner.test_frame=test_frame
        runner.run(a.candidate,a.out,a.pin)
