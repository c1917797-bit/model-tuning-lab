"""S104, CODA-inspired paired column stripes on the four retained Q32 frames.

One MAIN single-card owner per captured TP shard. Only time the three FFN
pieces, including activation concatenation, allocations and complete Down.
No new kernel, no communication, no service. Audit one or all four results
with python3 -B stripe104.py audit OWNER/stripe104.json [...]. Exit 2 means
an accurate rejection, distinct from an invalid or incomplete record.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import sys
import time

HERE = Path(__file__).resolve().parent
CAPTURE = "8331460ac2dc1a241ab1abb1256a259aae3a367e2faf6865588d8bc0db8ee04b"
READERS = {"tw_inputs.py": "0a54142db04da63b2f0893ebd1adb17246c3b4ab8b4aaf7195cdd9bb89cae9b4",
           "audit_tw.py": "6bca42626fd70bd0552550e22fc177de6f3fb8e4a273e73477eef469ce24b708",
           "tw_capture.py": "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000"}
# Ordered tri21_flow.LAYOUT row pins from S34.
MAPS = {7184: "352b872487a0a98ca14fbeb8d15fa36a4ababe69a9566eadaa96b48f410ddf1e",
        7200: "d2cf13053047a71601317fc241f6dca47f075f870deafc85d56acf705073beee",
        7722: "0173b51c0ef7e67de800ba07940fcbc2322bde4e5a5b7ef463cfd8665825c283",
        7218: "10c0722a07fdc37e709df885a3946fbc1f54805cc531c4c63bf247495511a75e"}
GEOM = ((17, 3, 7184), (35, 2, 7200), (48, 19, 7722), (55, 14, 7218))
WARM, N, BURST = 2, 12, 6
FLOOR, WINS = 0.261, 10
CLOCKS = ("wall_ms", "device_ms")
FIELDS = ("gate", "up", "activation", "down")
KEYS = ("norm1", "wup", "wd", "up", "act", "down")
STACK = "2.10.0.post7"


def check(ok, label):
    if not ok:
        raise ValueError("S104 " + label)


def parts(n):
    k = (n+576)//1152*384
    m = k//12
    a = [[(n*z+11)//12 + i*m + j for z in range(12) for j in range(m)] for i in (0, 1)]
    used = set(a[0]+a[1])
    a.append([j for j in range(n) if j not in used])
    rows = sum(a, [])
    check(n in MAPS and sorted(rows) == list(range(n)) and
          sha256(",".join(map(str, rows)).encode()).hexdigest() == MAPS[n], "row order")
    return a


def split_weights(t, w):
    """Prepare once. Within each band gate and up share every input column."""
    check(w.ndim == 2 and w.shape[0] % 4 == 0, "weight geometry")
    gate, up = w.chunk(2, dim=0)
    return tuple(t.cat(pair, dim=0) for pair in zip(gate.chunk(2, 0), up.chunk(2, 0)))


def ffn(t, swiglu, x, weights, wd, witness=None):
    """The timed path shares the exact linear/activation calls with the probe."""
    linear = t.nn.functional.linear
    if len(weights) == 1:
        pre = linear(x, weights[0])
        act = swiglu(pre)
        if witness is not None:
            witness.extend(pre.chunk(2, dim=1))
        del pre
    else:
        acts = []
        for weight in weights:
            pre = linear(x, weight)
            acts.append(swiglu(pre))
            if witness is not None:
                witness.append(pre.chunk(2, dim=1))
            del pre
        if witness is not None:
            witness[:] = [t.cat(cols, dim=1) for cols in zip(*witness)]
        act = t.cat(acts, dim=1)
        del acts
    if witness is not None:
        witness.append(act)
    return linear(act, wd)


def geometry(step, layer, n):
    return dict(step=step, layer=layer, rows=n, pieces=list(map(len, parts(n))), order=MAPS[n])


def config(card):
    check(type(card) is int and 2 <= card <= 5, "physical card")
    return dict(stage="stripe104", capture=CAPTURE, physical=card, logical=0, rank=card-2,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                readers=READERS, torch_npu=STACK, scope="three independent FFN pieces",
                model=False, formal=False, collective=False, warm=WARM, pairs=N, burst=BURST,
                min_wins=WINS, floor_ms=FLOOR, gate_up_nz={"A": [8704], "B": [4352, 4352]},
                down_nd=[5120, 4352], full_k=[5120, 4352], weight_setup_timed=False,
                activation_cat_timed=True, allocations_timed=True)


def clock(pairs, field):
    a, b = ([row[arm][field] for row in pairs] for arm in "AB")
    diffs = [x-y for x, y in zip(a, b)]
    by_order = {s: median(diffs[i::2]) for i, s in enumerate(("AB", "BA"))}
    wins = sum(d > 0 for d in diffs)
    return dict(a_ms=median(a), b_ms=median(b), saved_ms=median(diffs),
                wins=wins, by_order=by_order, passed=wins >= WINS and
                median(diffs) >= FLOOR and min(by_order.values()) > 0)


def counts(values, shapes):
    check(type(values) is list and len(values) == len(shapes) and
          all(type(v) is int and 0 <= v <= n for v, n in zip(values, shapes)), "count/coverage")
    return sum(values)


def assess(f, expected):
    check(f["geometry"] == geometry(*expected), "geometry")
    widths = f["geometry"]["pieces"]
    mismatches = {}
    check(set(f["probe"]) == {"A", "B"}, "probe arms")
    for arm, probe in f["probe"].items():
        check(set(probe) == set(FIELDS), "probe fields")
        mismatches[arm] = {key: counts(probe[key], [m*(5120 if key == "down" else 4352)
                                                    for m in widths]) for key in FIELDS}
    rows = f["samples"]
    if any(any(x.values()) for x in mismatches.values()):
        check(rows == [], "timed inaccurate preflight")
        return dict(exact=False, eligible=False, mismatches=mismatches)
    check(type(rows) is list and 0 < len(rows) <= WARM+N, "sample count")
    for i, row in enumerate(rows):
        order = ("AB", "BA")[i % 2]
        check(row["order"] == order, "AB/BA order")
        for j, arm in enumerate(order):
            s = row[arm]
            check(all(type(s[k]) in (float, int) and isfinite(s[k]) and s[k] > 0 for k in CLOCKS)
                  and type(s["peak"]) is int and s["peak"] >= 0, "clock or allocation")
            if counts(s["changes"], [m*5120 for m in widths]):
                check(i == len(rows)-1 and set(row) == {"order", *order[:j+1]}, "ignored drift")
                return dict(exact=False, eligible=False, rejected=arm, pair=i, changes=s["changes"])
    check(len(rows) == WARM+N, "incomplete timing")
    pairs = rows[WARM:]
    peaks = {a: max(row[a]["peak"] for row in pairs) for a in "AB"}
    clocks = {k: clock(pairs, k) for k in CLOCKS}
    return dict(exact=True, peak_bytes=peaks, **clocks,
                eligible=peaks["B"] <= peaks["A"] and all(c["passed"] for c in clocks.values()))


def audit(reports):
    check(len(reports) in (1, 4), "one or four independent owners")
    results = {}
    for report in reports:
        cfg = report["config"]
        check(cfg == config(cfg["physical"]) and cfg["rank"] not in results, "rank or source")
        check(len(report["frames"]) == len(GEOM), "frame count")
        results[cfg["rank"]] = [assess(f, shape) for f, shape in zip(report["frames"], GEOM)]
    ok = all(f["eligible"] for rows in results.values() for f in rows)
    return dict(ranks=results, independent=True, formal=False, model=False,
                all_supplied_pass=ok, eligible_for_tp4=len(results) == 4 and ok)


def capture(root, rank):
    lib = Path(os.environ["Q38_TW_LIB"]).resolve(strict=True)
    check(all(sha256((lib/k).read_bytes()).hexdigest() == v for k, v in READERS.items()),
          "capture reader")
    sys.path.insert(0, str(lib))
    import tw_inputs as ti
    import tw_capture as tc
    check(all(Path(sys.modules[Path(k).stem].__file__).resolve() == lib/k for k in READERS),
          "unexpected capture module")
    check(root.resolve(strict=True) == root and root.name == "candidate" and
          root.parent.name == "q38tw-frame03.RBT4Om1Z", "capture path")
    plan = ti.plan(root, rank)
    check(plan["plan_sha"] == CAPTURE and
          tuple((f["step"], f["layer"], f["rows"]) for f in plan["frames"]) == GEOM,
          "capture plan")
    return ti, tc, plan["frames"]


def load(t, ti, root, rank, f):
    folder = root/ti.PLUGIN/f"rank-{rank}"
    ti.private(folder)
    step = f["step"]
    data = (folder/f"{step}.json").read_bytes()
    check(sha256(data).hexdigest() == f["metadata"][rank], "manifest")
    meta = json.loads(data)["tensors"]
    shapes = ti.shapes(f["rows"], f["layer"])
    check(meta["wd"]["fmt"] == 2, "S38 Down must be ND")
    result = {}
    for key in KEYS:
        b = bytearray(ti.raw(folder, step, key, meta[key]).read_bytes())
        check(sha256(b).hexdigest() == meta[key]["sha256"], "raw data " + key)
        x = t.frombuffer(b, dtype=t.int16).view(t.bfloat16).reshape(shapes[key])
        check(bool(t.isfinite(x).all()), "nonfinite " + key)
        result[key] = x
    return result


def compare(t, x, gold):
    check(x.device.type == "npu" and x.dtype == gold.dtype == t.bfloat16 and
          x.shape == gold.shape, "BF16 geometry")
    host = x.detach().cpu().contiguous()
    return int((host.view(t.int16) != gold.contiguous().view(t.int16)).sum())


def sample(t, call, targets, start, stop):
    t.npu.synchronize()
    base = t.npu.memory_allocated()
    t.npu.reset_peak_memory_stats()
    tic = time.perf_counter_ns()
    start.record()
    for _ in range(BURST):
        out = call()
    stop.record()
    t.npu.synchronize()
    wall = (time.perf_counter_ns()-tic)/1e6/BURST
    device = start.elapsed_time(stop)/BURST
    peak = int(t.npu.max_memory_allocated() - base)
    check(len(out) == len(targets) == 3 and
          all(x.shape == y.shape and x.dtype == y.dtype == t.bfloat16 for x, y in zip(out, targets)),
          "timed Down geometry")
    diff = [(x.view(t.int16) != y.view(t.int16)).sum(dtype=t.int32) for x, y in zip(out, targets)]
    return dict(wall_ms=wall, device_ms=device, peak=peak, changes=t.stack(diff).cpu().tolist())


def replay(t, tn, tensors, shape):
    def pack(w):
        p = tn.npu_format_cast(w.npu(), 29)
        check(tn.get_npu_format(p) == 29 and compare(t, tn.npu_format_cast(p, 2), w) == 0,
              "NZ round trip")
        return p

    t.npu.synchronize()
    stripes = split_weights(t, tensors["wup"])
    weights = {"A": (pack(tensors["wup"]),), "B": tuple(pack(w) for w in stripes)}
    wd = tensors["wd"].npu()
    check(tn.get_npu_format(wd) == 2, "Down ND")
    ids = [t.tensor(q, dtype=t.long) for q in parts(shape[2])]
    xs = [tensors["norm1"].index_select(0, i).npu() for i in ids]
    check(all(tn.get_npu_format(x) == 2 for x in xs), "input ND")
    targets = [tensors["down"].index_select(0, i).npu() for i in ids]
    swiglu = t.ops.npu.npu_swiglu

    def probe(arm):
        diffs = {k: [] for k in FIELDS}
        for idx, x in zip(ids, xs):
            witness = []
            down = ffn(t, swiglu, x, weights[arm], wd, witness)
            gate, up = tensors["up"].index_select(0, idx).chunk(2, dim=1)
            refs = (gate, up, tensors["act"].index_select(0, idx), tensors["down"].index_select(0, idx))
            check(len(witness) == 3, "preactivation or activation")
            for key, actual, gold in zip(FIELDS, (*witness, down), refs):
                diffs[key].append(compare(t, actual, gold))
        return diffs

    def run(arm):
        return tuple(ffn(t, swiglu, x, weights[arm], wd) for x in xs)

    f = dict(geometry=geometry(*shape), probe={a: probe(a) for a in "AB"}, samples=[])
    if not any(any(v) for p in f["probe"].values() for v in p.values()):
        start, stop = (t.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        stop.record()
        for i in range(WARM+N):
            order = ("AB", "BA")[i % 2]
            row = {"order": order}
            f["samples"].append(row)
            for arm in order:
                row[arm] = sample(t, lambda: run(arm), targets, start, stop)
                if any(row[arm]["changes"]):
                    break
            else:
                continue
            break
    for arm, reference in (("A", (tensors["wup"],)), ("B", stripes)):
        check(all(compare(t, tn.npu_format_cast(p, 2), w) == 0
                  for p, w in zip(weights[arm], reference)), "mutated weight")
    check(compare(t, wd, tensors["wd"]) == 0 and
          all(compare(t, x, tensors["norm1"].index_select(0, i)) == 0 and
              compare(t, y, tensors["down"].index_select(0, i)) == 0
              for x, y, i in zip(xs, targets, ids)), "mutated input or target")
    return f


def run(card, root):
    cfg = config(card)
    rank = cfg["rank"]
    out = Path(os.environ["QWEN_RUN_EVIDENCE"])/"stripe104.json"
    check(out.parent.name.startswith("tw104-") and f".physical-{card}." in out.parent.name and
          not out.exists() and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(rank), "MAIN owner")
    ti, tc, frames = capture(root, rank)
    import torch as t
    import torch_npu as tn
    t.set_num_threads(2)
    t.npu.set_device(0)
    check(version("torch_npu") == STACK and t.npu.device_count() == 1 and
          tc.physical(0) == card, "runtime or card")
    t.npu.config.allow_internal_format = True
    report = dict(config=cfg, frames=[])
    with t.inference_mode():
        for f, shape in zip(frames, GEOM):
            row = replay(t, tn, load(t, ti, root, rank, f), shape)
            report["frames"].append(row)
            print(json.dumps(dict(step=f["step"], rank=rank, result=assess(row, shape)),
                             allow_nan=False), flush=True)
    check(tc.physical(0) == card, "device changed")
    audit([report])
    with out.open("x") as stream:
        print(json.dumps(report, sort_keys=True, allow_nan=False), file=stream)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    worker = modes.add_parser("run")
    worker.add_argument("physical", type=int, choices=range(2, 6))
    worker.add_argument("root", type=Path)
    modes.add_parser("audit").add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    if args.action == "run":
        run(args.physical, args.root)
    else:
        data = audit([json.loads(f.read_bytes()) for f in args.files])
        print(json.dumps(data, sort_keys=True, allow_nan=False))
        sys.exit(0 if data["all_supplied_pass"] else 2)
