"""S139. Paired GateUp and guarded Down on true Q32 mixed-frame prefixes.

Reuse S33 input checks, device binding, worker, BF16 comparison and file audit.
The negative control always uses NZ Down with the original activation.
"""
import argparse
import json
from pathlib import Path
from types import FunctionType
import range33 as base
from range33 import HERE, ti, sha, check, compare, identity

PARENT = "585192e561c2913b44ea456b52c256f18934571ca27f823cb0fe80369c7cacad"
FIELDS = ("gate_up", "act", "down", "down_fixed", "down_unguarded")
HEIGHTS = base.HEIGHTS + (2176, 2944, 2960, 2976, 2994, 3456, 3498)


def plan(root, rank=None):
    check(sha(HERE/"range33.py") == PARENT and Path(base.__file__).resolve() == HERE/"range33.py",
          "parent")
    cfg = base.plan(root, rank)
    parent = cfg.pop("pin")
    cfg.update(stage="S139", parent=parent, heights=list(HEIGHTS), fields=list(FIELDS),
               programs={f: sha(HERE/f) for f in ("band139.py", "band139_owner.sh")},
               down_nd=[33, 48], control="native ND", candidate="paired NZ and guarded NZ Down")
    cfg["pin"] = identity(cfg)
    return cfg


def paired(t, w):
    check(len(w) % 4 == 0, "paired width")
    a, b, c, d = w.chunk(4, dim=0)
    return t.cat((a, c), 0), t.cat((b, d), 0)


def restore(t, x, y, dim):
    a, c = x.chunk(2, dim=dim)
    b, d = y.chunk(2, dim=dim)
    return t.cat((a, b, c, d), dim)


def guarded(h):
    return 33 <= h <= 48


def screen(t, npu, d, f, formats):
    n = f["rows"]
    check(tuple(d["wup"].shape) == (8704, 5120) and tuple(d["wd"].shape) == (5120, 4352)
          and all(int(npu.get_npu_format(d[k])) == formats[k] == 2 and d[k].dtype == t.bfloat16
                  for k in ("wup", "wd")), "weights")
    band = tuple(npu.npu_format_cast(v, 29) for v in paired(t, d["wup"]))
    down = npu.npu_format_cast(d["wd"], 29)
    check(all(int(npu.get_npu_format(w)) == 29 for w in (*band, down)), "no NZ")
    nd = lambda w: npu.npu_format_cast(w, 2)
    check(compare(t, restore(t, nd(band[0]), nd(band[1]), 0), d["wup"]) == base.ZERO
          and compare(t, nd(down), d["wd"]) == base.ZERO, "repack")
    linear = t.nn.functional.linear
    swiglu = t.ops.npu.npu_swiglu
    out = []
    for h in HEIGHTS + (n,):
        x = d["norm1"][:h]
        ref = linear(x, d["wup"])
        act = swiglu(ref)
        target = linear(act, d["wd"])
        if h == n:
            for a, b in zip((ref, act, target), ("up", "act", "down")):
                check(compare(t, a, d[b]) == base.ZERO, "capture drift")
        left, right = (linear(x, w) for w in band)
        val = t.cat((swiglu(left), swiglu(right)), dim=1)
        w = nd(down) if guarded(h) else down
        check(int(npu.get_npu_format(w)) == (2 if guarded(h) else 29), "down format")
        out.append([h, compare(t, restore(t, left, right, 1), ref), compare(t, val, act),
                    compare(t, linear(val, w), target), compare(t, linear(act, w), target),
                    compare(t, linear(act, down), target)])
        del left, right, val, w, target, act, ref
    return dict(step=f["step"], layer=f["layer"], rows=out)


def inspect(cfg, docs):
    frames = cfg["inputs"]["frames"]
    check(len(docs) == 4 and len(frames) == 4, "coverage")
    bad = {k: {} for k in FIELDS}
    counts = dict.fromkeys(FIELDS, 0)
    for rank, v in enumerate(docs):
        check((rank, rank+2, cfg) == (v["rank"], v["physical"], v["config"])
              and len(v["frames"]) == 4 and v["versions"] == docs[0]["versions"], "binding")
        for f, r in zip(frames, v["frames"]):
            check((r["step"], r["layer"]) == (f["step"], f["layer"])
                  and [a[0] for a in r["rows"]] == list(HEIGHTS)+[f["rows"]], "row binding")
            for h, *fields in r["rows"]:
                check(len(fields) == len(FIELDS), "fields")
                for k, (n, first), width in zip(FIELDS, fields, (8704, 4352, 5120, 5120, 5120)):
                    check(type(n) is int and type(first) is int and
                          ((n == 0 and first == -1) or (n > 0 and 0 <= first <= h*width-n)),
                          "count")
                    if n:
                        bad[k][h] = bad[k].get(h, 0) + 1
                        counts[k] += n
    return dict(stack=docs[0]["versions"], failures=bad, unequal_elements=counts,
                per_field=16*(len(HEIGHTS)+1), formal=False, decode=False, pin=cfg["pin"],
                guarded_exact=not any(counts[k] for k in FIELDS[:-1]),
                negative_reproduced=bad["down_unguarded"] == dict.fromkeys(range(33, 49), 16),
                service=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pin")
    opt = parser.parse_args()
    env = dict(vars(base), plan=plan, screen=screen, inspect=inspect)
    if opt.out:
        check(opt.pin and not opt.results, "run")
        return FunctionType(base.run.__code__, env)(opt.candidate, opt.out, opt.pin)
    if not opt.results:
        print(json.dumps(plan(opt.candidate), sort_keys=True))
        return
    report = FunctionType(base.audit.__code__, env)(opt.candidate, opt.results, opt.pin)
    print(json.dumps(report, sort_keys=True))
    if not (report["guarded_exact"] and report["negative_reproduced"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
