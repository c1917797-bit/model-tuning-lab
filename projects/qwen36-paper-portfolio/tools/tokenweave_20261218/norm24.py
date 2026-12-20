"""ALT §4.2 consumer layout propagation on four sealed mixed frames.

https://wanhaoran.github.io/assets/papers/alt_eurosys.pdf#page=6
A restores logical AddNorm2 before BA. B keeps its packed row order through
the same shape BA GEMM and restores the narrow output before GDN. When the
next layer uses full attention, QKV is already computed and B drops the dense
AddNorm2 restore. Both arms still check every logical output after timing.
This tests the projection boundary only. It never writes serving code or RAW.

Q38_BA_FMT must match observed weight format (2 ND, 29 NZ).
Plan: norm24.py CANDIDATE. Audit: norm24.py CANDIDATE OWNER/results --pin SHA.
Use norm24_owner.sh under the same MAIN owner contract as xy23_owner.sh.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from types import FunctionType, ModuleType

import xy23 as xy
from xy23 import base, runner, check, sha, identity, HERE, ARMS, BURST, FIELDS, FRAMES, N

MODEL = Path("/home/chicaihong/ascend/qwen38-runtime.gnYVlVHs/model")
INDEX = "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df"
PINS = {
    4: dict(b="e1d8a7f55cafc92896ce201c096d21832cd1cac88c1be75980598f5d78ab82c0",
            a="5bd456397980252e77eca90d6972236812e77fef153375b2f1d61fe12936c95a"),
    20: dict(b="43e268d39de515b9d24732ce98db3ea18d62aa4870f40fc5fc57397f6a7b3d5e",
             a="b8b86988aed15e54babb9902665d75143a3f44b319af16f7232d36773bc308a2"),
}
PROTOCOL = {
    "xy23.py":"0456dc00bab696b87c0c416524706bb72e7d4c20fd1a865898dbc7a15b38200a",
    "xy23_owner.sh":"80823130c26852da2a27d4f7f9051bb5dedf25144e2691ea4732d4a1a97e6c38",
}


def fmt():
    v = os.environ.get("Q38_BA_FMT")
    check(v in ("2","29"), "set Q38_BA_FMT to 2 or 29 from the live BA weights")
    return int(v)


def load_weights():
    """Read only the four pinned tensor ranges. No torch or device needed."""
    index = MODEL/"model.safetensors.index.json"
    check(MODEL.is_dir() and not MODEL.is_symlink() and index.is_file()
          and not index.is_symlink(), "weight index path")
    data = index.read_bytes()
    check(sha256(data).hexdigest()==INDEX, "model index drift")
    mapping = json.loads(data)["weight_map"]
    weights = {}
    for layer,pins in PINS.items():
        parts = []
        for suffix in ("b","a"):
            key = f"model.language_model.layers.{layer}.linear_attn.in_proj_{suffix}.weight"
            name = mapping[key]
            path = MODEL/name
            check(Path(name).name==name and name.endswith(".safetensors")
                  and path.is_file() and not path.is_symlink(), "shard path")
            with path.open("rb") as f:
                size = int.from_bytes(f.read(8),"little")
                check(0 < size <= 100_000_000, "header size")
                desc = json.loads(f.read(size))[key]
                start,end = desc["data_offsets"]
                check(desc["shape"]==[48,5120] and desc["dtype"]=="BF16"
                      and 0<=start<end and end-start==48*5120*2, "BA weight geometry")
                f.seek(8+size+start)
                raw = f.read(end-start)
                check(sha256(raw).hexdigest()==pins[suffix], "weight drift "+key)
                parts.append(raw)
        # Non-interleaved Qwen3.5 GDN. Column parallelism splits B and A
        # separately across TP ranks, then concatenates rank-local B before A.
        stride = 12*5120*2
        weights[layer] = [b"".join(v[r*stride:(r+1)*stride] for v in parts) for r in range(4)]
    return weights


def manifest(weights):
    return dict(model=str(MODEL), index_sha256=INDEX, weight_format=fmt(), shape=[24,5120],
                rank_local_order=["b","a"], dtype="BF16",
                rank_sha256={str(l):[sha256(v).hexdigest() for v in parts]
                             for l,parts in weights.items()})


def device_weight(t, rank, layer, device):
    import torch_npu
    raw = load_weights()[layer][rank]
    w = t.frombuffer(bytearray(raw),dtype=t.bfloat16).reshape(24,5120).to(device)
    if fmt()==29:
        w = torch_npu.npu_format_cast(w,29)
    check(int(torch_npu.get_npu_format(w))==fmt(), "BA weight format")
    check(w.cpu().contiguous().view(t.int16).numpy().tobytes()==raw, "BA device roundtrip")
    return w


def transformed(control, gdn):
    """Keep the original side-stream lifetime fence for both kinds of consumers."""
    source = Path(control.__file__).read_bytes()
    check(sha256(source).hexdigest()==xy.LEAN, "ALT source drift")
    if gdn:
        old = '                out[key] = t.index_select(packed, 0, inv)'
        new = '                out[key] = packed if key == "norm2" else t.index_select(packed, 0, inv)'
    else:
        old = '            if packed_out and key == "res2":'
        new = '''            if packed_out and key == "norm2":
                # QKV consumed all pieces on main. Fence their origin
                # before they can be released without a main-stream cat.
                release_on_origin()
                out[key] = ResidualPieces(tuple(piece[name] for piece in pending),
                                          stream,order,k)
                continue
''' + old
    check(source.count(old.encode())==1, "ALT restore anchor")
    body = source.replace(old.encode(),new.encode())
    flow = ModuleType("norm24_lean")
    exec(compile(body,"<norm24>","exec"),vars(flow))
    check(flow.reference is control.reference and flow.RESTORE=="select", "candidate binding")
    return flow,sha256(body).hexdigest()


def geometry(n):
    [(step,layer,_)] = [f for f in FRAMES if f[2]==n]
    nxt = layer+1
    check(nxt in PINS or nxt in (3,15), "unclassified next layer")
    return nxt


def describe(n,control):
    gdn = geometry(n) in PINS
    layout = xy.layout(control,n)["A"]
    _,pin = transformed(control,gdn)
    # Logical tensor payload, excluding indices, cache effects and overhead.
    # Full attention also removes a cat. Count one read and one write each.
    return dict(A=layout,B=layout,consumer="gdn_ba" if gdn else "full_qkv",
                candidate_sha256=pin,fields=list(FIELDS)+(["ba"] if gdn else []),
                logical_bytes_avoided_per_rank=4*n*(5120-24 if gdn else 2*5120))


def plan(root,rank=None):
    check(Path(xy.__file__).resolve()==HERE/"xy23.py" and Path(__file__).resolve()==HERE/"norm24.py",
          "protocol import path")
    for name,pin in PROTOCOL.items():
        check(sha(HERE/name)==pin,"protocol drift "+name)
    prev,frames = xy.plan(root,rank)
    control = xy.deployed()
    cfg = dict(prev,stage="consumer_layout_screen",ba=manifest(load_weights()),
               layouts={str(n):describe(n,control) for _,_,n in FRAMES},
               ba_reference="linear(captured_logical_norm2,checkpoint_tp4_BA)",
               ba_captured=False,serving_hook_tested=False,recurrence_tested=False)
    cfg["sources"].update({f:sha(HERE/f) for f in ("norm24.py","norm24_owner.sh")})
    cfg.pop("pin")
    cfg["pin"] = identity(cfg)
    return cfg,frames


def test_frame(t,dist,d,stream,norm):
    n = len(d["x"])
    nxt = geometry(n)
    control = xy.deployed()
    desc = describe(n,control)
    gdn = nxt in PINS
    candidate,pin = transformed(control,gdn)
    check(pin==desc["candidate_sha256"], "candidate changed")
    device = d["x"].device
    ref = dict(d)
    if gdn:
        weight = device_weight(t,dist.get_rank(),nxt,device)
        ref["ba"] = t.nn.functional.linear(d["norm2"],weight)
    flows = dict(A=control,B=candidate)
    inputs = {arm:xy.prepare(t,d,stream,flow,desc[arm]) for arm,flow in flows.items()}
    result = dict(layout=desc,compute_sha256=xy.LEAN,trace={},samples=[])

    def ar(y):
        dist.all_reduce(y)
        return y

    def sample(arm,retain):
        state,order,k = inputs[arm]
        flow = flows[arm]
        def call():
            out = flow.compute(t,state,ar,norm,order,k,stream)
            if gdn:
                ba = t.nn.functional.linear(out["norm2"],weight)
                out["ba"] = t.index_select(ba,0,order[1]) if arm=="B" else ba
            return out
        dist.barrier()
        t.npu.synchronize()
        t.npu.reset_peak_memory_stats()
        start = t.npu.memory_allocated()
        stamp = time.perf_counter_ns()
        saved,ms = base.burst(t,call,2,retain)
        wall = (time.perf_counter_ns()-stamp)*1e-6
        peak = t.npu.max_memory_allocated()-start
        failed = []
        for out in saved:
            out["res2"] = flow.logical_residual(t,out["res2"],stream,order,k)
            if arm=="B":
                raw = out["norm2"]
                out["norm2"] = (t.index_select(raw,0,order[1]) if gdn else
                                flow.logical_residual(t,raw,stream,order,k))
            failed.append(runner.failed(t,out,ref,desc["fields"]))
        flag = t.tensor([int(not any(failed))],dtype=t.int32,device=device)
        value = dict(burst_ms=ms,wall_ms=wall,base=start,peak=peak,failed=failed)
        return value,int(ar(flag).item())==4

    for i in range(-1,N):
        order = list(ARMS) if i<0 else xy.sequence(i)
        record = result["trace"] if i<0 else {}
        if i>=0:
            result["samples"].append(dict(order=order,values=record))
        for arm in order:
            record[arm],ok = sample(arm,i<0)
            if not ok:
                return result
    result["complete"] = True
    return result


def audit(root,out,pin):
    # Reuse XY23's exact owner, clock, peak, arm order and rank checks. Add
    # the independent BA field only to the two GDN frames' check counts.
    report = FunctionType(xy.audit.__code__,dict(vars(xy),plan=plan))(root,out,pin)
    extra = sum(geometry(n) in PINS for _,_,n in FRAMES)*4*len(ARMS)
    report["ba_reconstruction_checks"] = extra*(BURST+N)
    report["retained_bf16_checks"] += extra*BURST
    report["timed_tail_bf16_checks"] += extra*N
    report["exact_output_checks"] += extra*(BURST+N)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    args = p.parse_args()
    if args.out:
        check(args.pin and not args.results,"run requires a frozen plan")
        runner.plan = plan
        runner.test_frame = test_frame
        runner.run(args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj = audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
