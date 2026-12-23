"""S92. Test FLUX input-side overlap on both regular pieces of four TP4 frames.

A uses in-place HCCL SUM and full AddNorm. B keeps the 12-zone BF16 order
via S34 exchange, then consumes the normalized shard in AllGatherMatmul.
Both use S38 layouts and return full residual, norm2 and QKV(Z). The tail,
O GEMM and inter-piece overlap are outside the interval. No service credit.
"""
import argparse
import json
from math import isfinite
import os
from pathlib import Path
import time

import cost34 as c
from cost34 import r, e, check, sha, identity, ti

HERE = Path(__file__).resolve().parent
PARENT = "72a7fbabccbdfe811485c86cafc554016df31ccf75579c7958a1da904b19313a"
FIELDS = ("ar1", "norm1", "res1", "up", "act", "down", "ar2", "norm2", "res2", "q")
TAIL = ("norm2", "res2", "q")
PROBE = (-3, -2, -1)
MODES = ("aiv", "ai_cpu")
MODE = os.environ.get("Q38_AG92_MODE", "aiv")


def plan(root, rank=None):
    prev = c.plan(root, rank)
    check(prev["pin"] == PARENT and sha(c.__file__) ==
          "0f283f2fe8cb955de87ea5415faac1d09131cedd310fb9383f7828d2e5189dd3"
          and c.HERE == e.HERE == r.HERE and MODE in MODES, "S34 identity")
    tree = e.frozen(Path(os.environ["Q38_EXCHANGE_TREE"]))
    extra = {f:sha(HERE/f) for f in ("flux92.py", "flux92_owner.sh")}
    out = dict(prev, stage="flux92", parent=prev["pin"], files92=extra, order_by_zone=tree,
               operator="npu_all_gather_base_mm", comm_mode=MODE, fields=list(FIELDS),
               schedule="2 regular pieces, 2 fused projections per piece, one stream",
               local="BF16 x3 by zone, quarter residual until full residual at end",
               format_A="S38", format_B="S38" if MODE=="aiv" else "ND fused weights",
               outside="O projection, tail, selectors, weight layout setup, no service",
               probe=list(PROBE), pairs=c.PAIRS, minimum=c.FLOOR, formal=False)
    out.pop("pin")
    return dict(out, pin=identity(out))


def weights(t, npu, d):
    t.npu.config.allow_internal_format = True
    out = {}
    for key in ("wup", "wq"):
        w = d[key]
        check(int(npu.get_npu_format(w)) == 2 and w.is_contiguous()
              and w.dtype == t.bfloat16 and w.shape[1] == 5120, "source "+key)
        if key == "wup" or w.shape[0] == 4096:
            z = npu.npu_format_cast(w, 29)
            check(int(npu.get_npu_format(z)) == 29 and z.data_ptr() != w.data_ptr()
                  and t.equal(npu.npu_format_cast(z, 2).view(t.int16), w.view(t.int16)), "NZ "+key)
            out[key] = z
        else:
            check(w.shape[0] == 3584, "QKV width")
            out[key] = w
    return out


def compute(t, dist, rank, d, parts, inputs, params, comm, op, arm, trace):
    norm = t.ops._C_ascend.npu_add_rms_norm_bias
    linear = t.nn.functional.linear
    result = []
    for (data, sl), x in zip(parts, inputs):
        def step(src, skip, key, w):
            if arm == "A":
                dist.all_reduce(src)
                a, _, b = norm(src, skip, d[key], None, 1e-6)
                return src, a, b, linear(a, params[w])
            local = e.exchange(t, dist, src, rank)
            part, _, b = norm(local, skip, d[key], None, 1e-6)
            weight = params[w] if MODE == "aiv" else d[w]
            y, a = op(part, weight.t(), comm, 4, gather_index=0, gather_output=True,
                      comm_turn=0, comm_mode=MODE)
            return local, a, b, y

        res = data["res"] if arm == "A" else data["res"][sl]
        a1, n1, b1, up = step(x, res, "w1", "wup")
        act = t.ops.npu.npu_swiglu(up)
        down = linear(act, d["wd"])
        a2, n2, b2, q = step(down.clone() if trace else down, b1, "w2", "wq")
        if arm == "B":
            full = x.new_empty(x.shape)
            dist.all_gather_into_tensor(full, b2)
            b2 = full
        if trace:
            result.append(dict(zip(FIELDS, (a1, n1, b1, up, act, down, a2, n2, b2, q))))
        else:
            result.append(dict(norm2=n2, res2=b2, q=q))
        del a1, n1, b1, up, act, down, a2, n2, b2, q
        if arm == "B":
            del full
    return result


def compare(t, parts, outputs, arm, trace):
    keys = FIELDS if trace else TAIL
    check(len(parts) == len(outputs) == 2, "piece coverage")
    counts = []
    for (data, sl), got in zip(parts, outputs):
        check(tuple(got) == keys, "fields")
        for key in keys:
            ref, actual = data[key], got[key]
            if arm == "B" and key in ("ar1", "res1", "ar2"):
                ref = ref[sl]
            check(ref.shape == actual.shape and actual.device == ref.device
                  and ref.dtype == actual.dtype == t.bfloat16, "ABI "+key)
            counts.append(int(t.count_nonzero(actual.view(t.int16) != ref.view(t.int16)).item()))
    return counts


def frame(t, dist, rank, d, n):
    import torch_npu as npu
    pg = dist.group.WORLD
    comm = pg._get_backend(t.device("npu")).get_hccl_comm_name(rank)
    check(isinstance(comm, str) and comm and dist.get_world_size()==4, "HCCL comm")
    params = weights(t, npu, d)
    parts = []
    for idx in r.parts(n)[:2]:
        ix = t.tensor(idx, dtype=t.long, device=d["o"].device)
        data = {k:d[k].index_select(0, ix) for k in ("o", "res", *FIELDS)}
        q = len(idx)//4
        parts.append((data, slice(rank*q, (rank+1)*q)))
    op = npu.npu_all_gather_base_mm
    begin, end = [t.npu.Event(enable_timing=True) for _ in range(2)]

    def sample(arm, trace):
        inputs = [p["o"].clone() for p, _ in parts]
        dist.barrier()
        t.npu.synchronize()
        base = t.npu.memory_allocated()
        t.npu.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        begin.record()
        outputs = compute(t, dist, rank, d, parts, inputs, params, comm, op, arm, trace)
        end.record()
        end.synchronize()
        wall = (time.perf_counter_ns()-start)*1e-6
        ms = float(begin.elapsed_time(end))
        peak = t.npu.max_memory_allocated() - base
        return dict(wall=wall, device=ms, extra=peak, diff=compare(t,parts,outputs,arm,trace))

    records = []
    for i in range(-3, c.PAIRS):
        order = "AB" if i==-3 else c.order(i)
        values = {a:sample(a, i==-3) for a in order}
        fail = t.tensor([int(any(any(x["diff"]) for x in values.values()))],
                        dtype=t.int32, device=d["o"].device)
        dist.all_reduce(fail)
        bad = int(fail.item())
        records.append(dict(index=i, order=order, samples=values, failed_ranks=bad))
        if bad:
            break
    return records


def inspect(cfg, docs):
    check(len(docs)==4 and len({d["pid"] for d in docs})==4, "rank count")
    for rank, d in enumerate(docs):
        check((d["rank"], d["physical"], d["pin"], d["env"])==(rank, rank+2, cfg["pin"], cfg["env"])
              and d["backend"]=="hccl" and d["torch_npu"]==r.NPU
              and d["torch"]==docs[0]["torch"] and d["torch"].split("+")[0]=="2.10.0"
              and [f["step"] for f in d["frames"]]==list(c.STEPS), "worker identity")
    rows = []
    checks = 0
    for j, step in enumerate(c.STEPS):
        source = [d["frames"][j]["pairs"] for d in docs]
        count = len(source[0])
        check(1<=count<=3+c.PAIRS and all(len(s)==count for s in source), "incomplete ranks")
        measured = []
        diff = {a:{} for a in c.ARMS}
        bad = 0
        for offset, points in enumerate(zip(*source)):
            i = offset-3
            order = "AB" if i == -3 else c.order(i)
            keys = FIELDS if i == -3 else TAIL
            check(not bad, "continued after drift")
            for p in points:
                check(p["index"]==i and p["order"]==order and set(p["samples"])==set(order),
                      "pair order")
                for a, record in p["samples"].items():
                    check(all(isfinite(record[k]) and record[k]>0 for k in ("wall","device"))
                          and type(record["extra"]) is int and record["extra"]>=0
                          and len(record["diff"])==2*len(keys), "invalid observation")
                    for field, value in zip(keys*2, record["diff"]):
                        check(type(value) is int and 0<=value<=2688*8704, "diff count")
                        checks += 1
                        if value:
                            diff[a][field] = diff[a].get(field, 0)+value
            bad = sum(any(any(rec["diff"]) for rec in p["samples"].values()) for p in points)
            check(all(p["failed_ranks"] == bad for p in points), "different ranks stopped")
            if i>=0:
                measured.append([p["samples"] for p in points])
        check(bad or len(measured)==c.PAIRS, "premature stop")
        summary = c.summarize(measured) if not bad else {"keep":False}
        rows.append(dict(step=step, diff=diff, pairs=len(measured), **summary))
    return dict(rows=rows, checks=checks, all_exact=not any(any(x["diff"].values()) for x in rows),
                eligible_for_chain=all(row["keep"] for row in rows), comm_mode=MODE,
                formal=False, accuracy=False, model_claim=False, measured_tail=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pin")
    opt = parser.parse_args()
    if opt.out:
        check(opt.pin and not opt.results, "frozen plan required")
        e.private(c.run, plan=plan, frame=frame)(opt.candidate, opt.out, opt.pin)
        return
    check(bool(opt.results)==bool(opt.pin), "audit plan")
    obj = (e.private(c.audit, plan=plan, inspect=inspect)(opt.candidate, opt.results, opt.pin)
           if opt.results else plan(opt.candidate))
    print(json.dumps(obj, sort_keys=True, allow_nan=False))
    if opt.results and not obj["eligible_for_chain"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
