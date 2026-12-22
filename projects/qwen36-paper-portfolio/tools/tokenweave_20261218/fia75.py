"""S75. Screen a private-stream FIA budget on one sealed S31 frame.

Two logical arms share the same private NPU stream. Switch the vector
limit only between synchronized blocks and restore even on failure. The
captured BF16 answer is used strictly after each block, never for output
selection. A strict failure in either arm is retained. No service or timing
credit, including when all outputs match.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import fia49 as old
from fia49 import (CAPTURE, OWNER, SHAPE, base, prior, require,
                   catalog, check_catalog, compare_ids, digest)

HERE = Path(__file__).resolve().parent
PINS = dict(old.PINS, **{"fia49.py":"183e6a5349ce39eb1cc7c094c07801d3f159806a6ca293a6e415dc1dac1117d0"})
N_BLOCKS, WARM, REPS = 128, 4, 64
VECTOR = 20
PLAN = dict(default="untouched", limited=VECTOR, block_pairs=N_BLOCKS, warm=WARM,
            reps=REPS, order="AB BA BA AB", geometry="S31 unmodified", matched_stream=True)


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    old.verify()
    require(Path(old.__file__).resolve()==HERE/"fia49.py" and old.source()==PINS["fia49.py"],
            "reader drift")


def order(i):
    return [0,1] if i%4 in (0,3) else [1,0]


def limits(api, main, side):
    def read(s):
        x=api.get_stream_limit(s)
        require(set(x)=={"cube_core_num","vector_core_num"}, "limit schema")
        return [x["cube_core_num"],x["vector_core_num"]]
    return [read(main),read(side)]


def proof(x, arm):
    baseline,active,end,reset=x
    require(all(len(s)==2 and all(len(v)==2 and all(type(n) is int for n in v)
            for v in s) for s in x), "resource fields")
    main,other=baseline
    require(main==other and (other[1]<=0 or other[1]>VECTOR) and baseline==reset and
            active==end==[main,[other[0],VECTOR] if arm else other],"vector policy")


def block(t,op,body,live,values,main,side,arm):
    api=t.npu
    require(main!=side and main==api.current_stream(),"stream identity")
    before=limits(api,main,side)
    try:
        if arm:
            api.set_stream_limit(side,vector_num=VECTOR)
        active=limits(api,main,side)
        proof([before,active,active,before],arm)
        wait=api.Event()
        wait.record(main)
        side.wait_event(wait)
        with api.stream(side):
            require(api.current_stream()==side,"current stream")
            clocks=[(api.Event(enable_timing=True),api.Event(enable_timing=True))
                    for _ in range(WARM+REPS)]
            held=[]
            for a,b in clocks:
                a.record()
                value=op(**body)
                b.record()
                held.append(value)
            complete=api.Event()
            complete.record(side)
        main.wait_event(complete)
        main.synchronize()
        side.synchronize()
        end=limits(api,main,side)
    finally:
        if arm:
            side.synchronize()
            api.reset_stream_limit(side)
    checks=[before,active,end,limits(api,main,side)]
    proof(checks,arm)
    require(main==api.current_stream(),"restore main")
    scores=[x[0] for x in held]
    inputs={x.untyped_storage().data_ptr() for x in body.values() if t.is_tensor(x)}
    ptrs={x.untyped_storage().data_ptr() for x in scores}
    require(len(ptrs)==len(scores) and ptrs.isdisjoint(inputs) and all(
        tuple(x.shape)==SHAPE and x.dtype==t.bfloat16 and x.device==body["query"].device
        for x in scores),"result binding")
    ids=catalog(t,t.stack(scores).cpu().contiguous(),values,live)
    ns=[round(a.elapsed_time(b)*1e6) for a,b in clocks]
    return dict(arm=arm,proof=checks,ids=ids,device_ns=ns)


def summarize(blocks,scores,reference):
    check_catalog(scores,reference)
    require(len(blocks)==N_BLOCKS,"incomplete")
    ids=[[],[]]
    times=[[],[]]
    for i,pair in enumerate(blocks):
        require([r["arm"] for r in pair]==order(i),"order")
        for r in pair:
            arm=r["arm"]
            proof(r["proof"],arm)
            require(r["proof"][0]==blocks[0][0]["proof"][0],"drift")
            require(len(r["ids"])==len(r["device_ns"])==WARM+REPS and
                    all(type(x) is int and 0<=x<len(scores) for x in r["ids"]) and
                    all(type(x) is int and x>0 for x in r["device_ns"]),"trial")
            ids[arm].extend(r["ids"])
            times[arm].extend(r["device_ns"][WARM:])
    require(set(ids[0]+ids[1])==set(range(len(scores))),"unused entry")
    v=[compare_ids(group,scores,True) for group in ids]
    for s,ns in zip(v,times):
        s.update(median_device_us=median(ns)/1000,measured=len(ns))
    return dict(native=v[0],limited=v[1],
                exact=not any(s["different_from_capture"] or s["nonfinite_calls"] for s in v),
                active=blocks[0][1]["proof"][1],restored=blocks[-1][-1]["proof"][-1],
                formal=False,numerical_gate_passed=False,device_tiling_proven=False)


def audit(data):
    verify()
    r = data["rank"]
    require(type(r) is int and r in range(4) and data["physical"] == r+2 and data["logical"] == 0
            and data["owner"] == OWNER and data["manifest"] == CAPTURE[r]
            and data["layer"] == 3 and data["step"] == 824 and data["role"] == "Aobs"
            and data["kv_rows"] == 2*sum(base.LENGTHS), "capture binding")
    require(data["source"] == source() and data["sources"] == PINS and data["plan"] == PLAN
            and data["args"] == base.KW and data["args_sha256"] == args_digest()
            and all(isinstance(data[k], str) and data[k] for k in ("torch", "torch_npu")),
            "execution binding")
    result = summarize(data["blocks"], data["scores"], data["reference"])
    require(result == data["summary"], "recomputed result")
    return result


def args_digest():
    return sha256(json.dumps(base.KW, sort_keys=True).encode()).hexdigest()


def run(rank, directory, pin):
    verify()
    require(rank in range(4) and pin == CAPTURE[rank], "unexpected capture")
    m, load = base.get_source(directory, pin, rank)
    require(m["owner"] == OWNER and m["role"] == "Aobs", "wrong owner")
    import torch as t
    import torch_npu as npu
    from tw_capture import physical
    t.set_num_threads(1)
    t.npu.set_device(0)
    require(physical(0) == rank+2 and t.npu.device_count() == 1, "physical mapping")
    with t.no_grad():
        kw, _, live = base.inputs(t, m, load)
        k, v, table = (kw[key] for key in ("key", "value", "block_table"))
        require(k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr() and
                k.storage_offset() == 0 and v.storage_offset() == base.PART and
                tuple(k.stride()) == tuple(v.stride()) == (2*base.PART, 256, 1) and
                tuple(table.shape) == (13, 266) and table.dtype == t.int32, "live KV")
        require(tuple(live.shape) == SHAPE and live.dtype == t.bfloat16
                and bool(t.isfinite(live).all()), "reference ABI")
        reference = digest(live.contiguous().view(t.int16))
        require(reference == m["files"]["score.bin"]["sha256"], "reference hash")

        def signature():
            for key, part in (("query","q.bin"), ("atten_mask","mask.bin"), ("block_table","table.bin")):
                x = kw[key] if key != "block_table" else table[:13,:260]
                require(digest(x.cpu().contiguous().view(t.uint8)) == m["files"][part]["sha256"],
                        "input bytes " + key)
            require(all(kw[key] == val for key, val in m["args"].items()), "original args")
            return {k: (x._version, x.data_ptr()) for k,x in kw.items() if t.is_tensor(x)}

        original = signature()
        count = prior.crosscheck(t, kw, load)
        scores, blocks = [], []
        main,side=t.npu.current_stream(),t.npu.Stream()
        op=npu.npu_fused_infer_attention_score
        for i in range(N_BLOCKS):
            blocks.append([block(t,op,kw,live,scores,main,side,a) for a in order(i)])
        require(signature()==original and prior.crosscheck(t,kw,load)==count
                and physical(0)==rank+2,"input mutation")
        record=dict(rank=rank,physical=rank+2,logical=0,manifest=pin,owner=m["owner"],
                    role=m["role"],layer=m["layer"],step=m["step"],kv_rows=count,
                    source=source(),sources=PINS,plan=PLAN,args=m["args"],args_sha256=args_digest(),
                    torch=str(t.__version__),torch_npu=str(npu.__version__),
                    reference=reference,blocks=blocks,scores=scores,
                    summary=summarize(blocks,scores,reference))
        audit(record)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=range(4))
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("pin", nargs="?")
    parser.add_argument("--audit", type=Path)
    try:
        args = parser.parse_args()
        fields = args.rank, args.directory, args.pin
        if args.audit:
            if any(x is not None for x in fields):
                parser.error("--audit takes only the sealed replay")
            require(args.audit.is_file() and not args.audit.is_symlink(), "invalid receipt")
            result = audit(json.loads(args.audit.read_bytes()))
            status = 0  # Successful recheck also reproduces a strict failure.
        else:
            if any(x is None for x in fields):
                parser.error("--rank, directory and pin required")
            result = run(*fields)
            status = 0 if result["summary"]["exact"] else 2
    except SystemExit as exc:
        raise SystemExit(1 if exc.code else 0)
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
    raise SystemExit(status)


if __name__ == "__main__":
    main()
