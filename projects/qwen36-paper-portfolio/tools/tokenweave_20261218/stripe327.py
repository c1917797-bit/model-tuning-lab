"""TP4 counterfactual on sealed yyp BF16 inputs. No model hooks or new NPU use.

The K64 layout and reduction trees are frozen before opening the input tensors.
We compare arithmetic to recorded NPU row and matrix hashes. A permutation in
the control arm is reversed before any cross-layout comparison.
"""
from pathlib import Path
from types import FunctionType
import json
import sys
import numpy as np

from tree262 import check, digest, read, trees, signature, load

W = 5120
STRIPE = (W + 11) // 12
TREE22 = "019c54fbce8c840a0914167816c113475b1132d2ff1eebc26a1443c331780ca4"
STRICT22 = "6db6c42eada75c26c034184fa883a42003f3db27baf8c2c68289d3de12126efe"


def cuts(n):
    check(type(n) is int and n >= 96, "K64 shape domain")
    g = 1280 * n
    h = ((g + 191) // 192) * 64
    return tuple((j // 3) * g + (j % 3) * h for j in range(13))


def sizes(n):
    # Minimum multiple of three rows to fit 12 equal K64 zones, 427 columns apiece.
    check(type(n) is int and n >= 96, "stripe shape")
    padded = 3 * ((STRIPE * n + 1279) // 1280)
    zone = padded * W // 12
    check(cuts(padded) == tuple(range(0, padded * W + 1, zone)) and zone >= STRIPE * n,
          "unaligned zones")
    return padded, zone


def pack(x):
    check(x.ndim == 2 and x.shape[1] == W and x.dtype == np.uint16, "source ABI")
    n = len(x)
    padded, zone = sizes(n)
    out = np.zeros((12, zone), dtype=np.uint16)
    data = out[:, :n*STRIPE].reshape(12, n, STRIPE)
    for k in range(12):
        cols = x[:, k*STRIPE:(k+1)*STRIPE]
        data[k, :, :cols.shape[1]] = cols
    return out.reshape(padded, W)


def restore(x, n):
    padded, zone = sizes(n)
    check(x.shape == (padded, W) and x.dtype == np.uint16, "packed ABI")
    data = x.reshape(12, zone)[:, :n*STRIPE].reshape(12, n, STRIPE)
    return data.transpose(1, 0, 2).reshape(n, -1)[:, :W].copy()


def contrast(controls, proposal):
    check(len(controls) == 4 and proposal.ndim == 2 and
          all(x.shape == proposal.shape and x.dtype == proposal.dtype == np.uint16
              for x in controls), "comparison shape")
    first = controls[0]
    stable = np.ones_like(first, dtype=bool)
    absent = np.ones_like(stable)
    for x in controls:
        stable &= x == first
        absent &= x != proposal
    diff = first != proposal
    return dict(words=int(first.size), stable_words=int(stable.sum()),
                changed_vs_identity=int(diff.sum()), changed_rows=int(diff.any(axis=1).sum()),
                stable_words_changed=int((stable & diff).sum()),
                matches_no_native_layout=int(absent.sum()))


def probe(root, out, home):
    check(digest(home/"tree22.py") == TREE22 and digest(home/"strict22.py") == STRICT22,
          "old oracle changed")
    sys.path.insert(0, str(home))
    import tree22 as model
    check(Path(model.__file__).resolve() == (home/"tree22.py").resolve() and
          Path(model.ex.__file__).resolve() == (home/"strict22.py").resolve(), "oracle import")
    trees(home)
    fixed = [z["trees"][0] for z in read(home/"tw22-tree-audit.json")["calibration"]["zones"]]
    forecast = FunctionType(model.predict.__code__, dict(vars(model), boundaries=cuts))
    cfg, frames = model.prepare(root, out)
    evidence = model.native(out, cfg)
    reports = []
    with np.errstate(over="raise", invalid="raise"):
        for frame, recorded in zip(frames, evidence, strict=True):
            step, layer, n = frame["step"], frame["layer"], frame["rows"]
            check((step, layer, n) == (recorded["step"], recorded["layer"], recorded["n"]),
                  "frame order")
            for src, dst in model.EDGES:
                samples = recorded["edges"][dst]["samples"]
                check(tuple(s["mode"] for s in samples) == model.MODES, "native placements")
                inputs = [model.raw(root, frame, rank, src) for rank in range(4)]
                controls = []
                for sample in samples:
                    pred = forecast(inputs, fixed, sample["mode"])
                    check(model.score(pred, sample)["matrix_exact"], "invalid arithmetic model")
                    controls.append(pred)
                mapped = [pack(x) for x in inputs]
                check(all(np.array_equal(restore(y, n), x)
                          for x, y in zip(inputs, mapped, strict=True)), "round trip")
                proposal = restore(forecast(mapped, fixed, "identity"), n)
                del mapped
                # Change both the physical row positions and the reduction size.
                shifted = [pack(np.pad(x[::-1], ((0, 3), (0, 0)))) for x in inputs]
                check(len(shifted[0]) != sizes(n)[0], "no height change")
                other = restore(forecast(shifted, fixed, "identity"), n+3)[:n][::-1]
                check(np.array_equal(proposal, other), "layout variance")
                reports.append(dict(step=step, layer=layer, edge=src, n=n,
                                    physical=sizes(n)[0], **contrast(controls, proposal)))
                del shifted, proposal, other, controls, inputs, pred
    totals = {k:sum(r[k] for r in reports) for k in
              ("words","stable_words","changed_vs_identity","changed_rows",
               "stable_words_changed","matches_no_native_layout")}
    return dict(oracle_matches=4*len(reports), invariant_pairs=len(reports),
                rows=sum(r["n"] for r in reports), totals=totals, cases=reports)


def context(job, home):
    classes = trees(home)
    prompts, a, _, lost_a = load(job, "A")
    second, d, _, lost_d = load(job, "D")
    check(prompts == second and not lost_a and len(lost_d) == 20, "reference split")
    stripe = [(v, min((i+1)*STRIPE, W)) for i, v in enumerate(classes)]
    check(not any(x == y for x, y in zip(classes, classes[1:])), "coalesce adjacent zones")
    counts = dict(local_changed=0, native_same=0, native_changed=0, stable_reference_at_risk=0)
    for j in a[0]:
        def eq(key):
            return all(x[j][1][key] == y[j][1][key] for x,y in zip(a,d,strict=True))
        if not eq("0.out.local"):
            counts["local_changed"] += 1
            continue
        def layout(frame):
            lo,hi,n = frame[0][j][0]
            check(all(m[j][0] == [lo,hi,n] for m in frame), "ranks disagree")
            return [signature(i,n,classes) for i in range(lo,hi)]
        left, right = layout(a), layout(d)
        same = eq("0.out.tp")
        check((left == right) == same, "unexplained native reduction")
        counts["native_same" if same else "native_changed"] += 1
        counts["stable_reference_at_risk"] += int(same and any(x != stripe for x in left))
    check(sum(counts[k] for k in ("local_changed","native_same","native_changed")) == 90,
          "incomplete packet")
    return counts


if __name__ == "__main__":
    root, out, home, job = map(Path, sys.argv[1:])
    short = context(job, home)
    actual = probe(root, out, home)
    print(json.dumps(dict(context_model=short, arithmetic=actual, npu_candidate=False,
                          formal=False, lossless=False), sort_keys=True))
