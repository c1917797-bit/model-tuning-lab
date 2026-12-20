"""Frozen offline test of the TP4 BF16 reduction tree hypothesis.

python3 -B tree22.py C OWNER/results  (beside strict22.py, original helper environment)
Calibration uses only step 35 unpermuted O -> ar1. The native true arm's
other 31 observations are holdouts. No fitting on a validation failure.
"""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

import strict22 as ex

check = ex.check
WIDTH, ZONES, BLOCK = 5120, 12, 64
CAL = (35, 2, 7200)
OWNER = "tw22-strict.hxiiyxHy"
CAPTURE = "q38tw-frame03.RBT4Om1Z"
PIN = "0e2ceecd61c3871eee306cb849f8bf681a3f1573855ab408beae2e514a66941c"
VERDICT = "7c045f19905955798ec66fd69223fcc1fda6039b2f6eb3e7c50a0a40771288b8"
FRAMES = ((17,3,7184),CAL,(48,19,7722),(55,14,7218))
MODES = ("identity","within","shift2","quarter")
EDGES = (("o","ar1"),("down","ar2"))


def candidates():
    # Commuting the two children of any binary addition is the same tree.
    # Six first pairs x two orders for the next leaf, plus three pairings.
    for a,b in combinations(range(4),2):
        c,d = [r for r in range(4) if r not in (a,b)]
        yield (((a,b),c),d)
        yield (((a,b),d),c)
        if a == 0:
            yield ((a,b),(c,d))


TREES = tuple(candidates())


def boundaries(n):
    # Pre-registered. In BF16 words, including slices that split one row.
    return tuple(((n*WIDTH*j + 1535)//1536)*128 for j in range(ZONES+1))


def unpack(bits):
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def add(left,right):
    # BF16 operands widened exactly. Round after EVERY binary operation.
    v = np.add(left,right,dtype=np.float32)
    raw = v.view(np.uint32)
    raw += np.uint32(0x7fff) + ((raw >> np.uint32(16)) & np.uint32(1))
    raw &= np.uint32(0xffff0000)
    return v


def evaluate(tree, inputs):
    def node(t):
        if isinstance(t,int):
            return inputs[t]
        return add(node(t[0]),node(t[1]))
    value = node(tree)
    check(np.isfinite(value).all(), "nonfinite BF16 prediction")
    return (value.view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def geometry(inputs):
    check(len(inputs) == 4 and all(x.ndim == 2 and x.shape == inputs[0].shape
          and x.shape[1] == WIDTH and x.dtype == np.uint16 for x in inputs), "TP4 input ABI")
    return len(inputs[0])


def fit(inputs, ref):
    n = geometry(inputs)
    check(n == CAL[2] and ref.shape == (n,WIDTH) and ref.dtype == np.uint16,
          "calibration geometry")
    cuts = boundaries(n)
    check(cuts == tuple(j*600*WIDTH for j in range(13)), "calibration partition")
    ranks = [x.reshape(-1) for x in inputs]
    truth = ref.reshape(-1)
    zones, selected = [], []
    for z, (start,end) in enumerate(zip(cuts,cuts[1:])):
        misses = [0]*len(TREES)
        for lo in range(start,end,BLOCK*WIDTH):
            hi = min(end,lo+BLOCK*WIDTH)
            x = [unpack(r[lo:hi]) for r in ranks]
            for i,tree in enumerate(TREES):
                misses[i] += int(np.count_nonzero(evaluate(tree,x) != truth[lo:hi]))
        exact = [i for i,m in enumerate(misses) if m == 0]
        zones.append(dict(zone=z, words=end-start, matches=len(exact),
                          min_wrong_words=min(misses), trees=[TREES[i] for i in exact]))
        if len(exact) == 1:
            selected.append(TREES[exact[0]])
    report = dict(step=CAL[0],layer=CAL[1],rows=n,source="o",result="ar1",mode="identity",
                  candidates=len(TREES),zones=zones,unique_zones=len(selected),
                  unmatched_zones=sum(z["matches"] == 0 for z in zones),
                  ambiguous_zones=sum(z["matches"] > 1 for z in zones))
    return (tuple(selected) if len(selected) == ZONES else None),report


def predict(inputs, trees, mode):
    n = geometry(inputs)
    check(len(trees) == ZONES and mode in MODES, "frozen trees and mode")
    cuts = boundaries(n)
    check(cuts[-1] == n*WIDTH, "partition tail")
    order = np.asarray(ex.row.rows(n,mode),dtype=np.intp)
    restored = np.empty((n,WIDTH),dtype=np.uint16)
    for begin in range(0,n,BLOCK):
        idx = order[begin:begin+BLOCK]
        # order maps physical to logical rows. Keep original column positions,
        # since even one BF16 word on the other side of a cut is material.
        ranks = [unpack(x[idx]).reshape(-1) for x in inputs]
        offset = begin*WIDTH
        buf = np.empty(len(idx)*WIDTH,dtype=np.uint16)
        filled = 0
        for tree,start,end in zip(trees,cuts,cuts[1:]):
            lo,hi = max(start-offset,0),min(end-offset,len(buf))
            if lo < hi:
                check(lo == filled, "partition hole")
                buf[lo:hi] = evaluate(tree,[x[lo:hi] for x in ranks])
                filled = hi
        check(filled == len(buf), "partial block")
        restored[idx] = buf.reshape(len(idx),WIDTH)
    return restored


def score(bits, sample):
    hashes = ex.row_hashes(sample,len(bits))
    different = sum(sha256(line).digest() != stamp for line,stamp in zip(bits,hashes))
    whole = sha256(bits).hexdigest() == sample["digest"]
    check(whole == (different == 0), "row and matrix receipts disagree")
    return dict(rows=len(bits), different_rows=different, matrix_exact=whole)


def raw(root, frame, rank, key):
    tw = ex.runner.tw_inputs
    folder = root/tw.PLUGIN/f"rank-{rank}"
    tw.private(folder)
    step = frame["step"]
    meta = folder/f"{step}.json"
    check(not meta.is_symlink(), "linked metadata")
    data = meta.read_bytes()
    check(sha256(data).hexdigest() == frame["metadata"][rank], "metadata drift")
    doc = json.loads(data)
    item = doc["tensors"][key]
    check((doc["step"],doc["rank"],doc["layer"]) == (step,rank,frame["layer"])
          and item["shape"] == [frame["rows"],WIDTH] and key in ("o","down","ar1"), "RAW ABI")
    path = tw.raw(folder,step,key,item)
    bits = np.fromfile(path,dtype="<u2",count=frame["rows"]*WIDTH)
    check(sha256(bits).hexdigest() == item["sha256"], "RAW source changed")
    x = bits.reshape(frame["rows"],WIDTH)
    check(all(not np.any((x[i:i+BLOCK] & 0x7f80) == 0x7f80) for i in range(0,len(x),BLOCK)),
          "nonfinite capture")
    return x


def prepare(root, out):
    check(sys.byteorder == "little" and np.dtype(np.float32).itemsize == 4, "host ABI")
    check(out.parent.name == OWNER and out.name == "results" and root.parent.name == CAPTURE
          and root.name == "candidate" and not out.is_symlink() and not root.is_symlink(),
          "wrong owner or capture")
    ex.runner.tw_inputs.private(out)
    check(ex.read(out.parent/"exit_code") == 2 and ex.sha(out/"verdict.json") == VERDICT,
          "original rejection or manifest changed")
    # Integrity pass only: no numerical observation of the holdouts.
    cfg,frames = ex.plan(root)
    check(cfg["pin"] == PIN and ex.EDGES == EDGES and ex.MODES == MODES and
          tuple((r["step"],r["layer"],r["rows"]) for r in frames) == FRAMES, "replay pin")
    return cfg,frames


def native(out, cfg):
    # This exact verdict is byte-identical to the independent strict22 audit.
    # All TP ranks had the same reduced outputs. Verify every receipt again
    # before using one copy. No strict-arm values enter the tree fit or score.
    data = (out/"verdict.json").read_bytes()
    check(sha256(data).hexdigest() == VERDICT, "verdict drift")
    report = json.loads(data)
    check(report["config"] == cfg and report["passed"] is False
          and report["gates"]["true_identity_vs_capture"] is True, "bad control")
    reference = None
    for arm in ex.ARMS:
        folder = out/arm
        ex.runner.tw_inputs.private(folder)
        files = [folder/f"rank-{r}.json" for r in range(4)]
        check(set(folder.iterdir()) == set(files) and ex.read(out/(arm+".rc")) == 0, "worker set")
        for r,path in enumerate(files):
            check(not path.is_symlink(), "linked worker")
            data = path.read_bytes()
            check(sha256(data).hexdigest() == report["ranks_sha256"][arm][r], "worker digest")
            if arm == "true" and r == 0:
                reference = json.loads(data)
    check(reference["config"] == cfg and reference["arm"] == "true" and reference["rank"] == 0
          and len(reference["frames"]) == len(FRAMES), "native worker")
    return reference["frames"]


def validate(root, frames, records, trees):
    checks = []
    for frame, recorded in zip(frames,records):
        step,layer,n = frame["step"],frame["layer"],frame["rows"]
        check((step,layer,n) == (recorded["step"],recorded["layer"],recorded["n"]),
              "wrong holdout frame")
        for src,dst in EDGES:
            samples = recorded["edges"][dst]["samples"]
            check(tuple(s["mode"] for s in samples) == MODES, "placement drift")
            inputs = [raw(root,frame,r,src) for r in range(4)]
            for s in samples:
                mode = s["mode"]
                if step == CAL[0] and src == "o" and mode == "identity":
                    continue
                metrics = score(predict(inputs,trees,mode),s)
                checks.append(dict(step=step,layer=layer,edge=dst,mode=mode,**metrics))
            del inputs
    total = sum(v["rows"] for v in checks)
    check(len(checks) == 31 and total == 227392, "holdout coverage")
    return dict(cases=len(checks), rows=total, compared_words=total*WIDTH,
                different_rows=sum(v["different_rows"] for v in checks),
                mismatched_cases=sum(not v["matrix_exact"] for v in checks),by_case=checks)


def run(root, out):
    cfg,frames = prepare(root,out)
    result = dict(test="native_true_bf16_reduction_order",device_execution=False,formal=False,
                  operator_replacement=False,owner=OWNER,original_strict_exit=2,
                  source_sha256=ex.sha(Path(__file__)),capture_pin=cfg["pin"],
                  strict_receipt_sha256=VERDICT,word_boundary="ceil(n*5120*j/1536)*128",
                  rounding="BF16 round-to-nearest-even after each binary addition",
                  passed=False,holdout=None)
    frame = frames[FRAMES.index(CAL)]
    with np.errstate(over="raise",invalid="raise"):
        trees,cal = fit([raw(root,frame,r,"o") for r in range(4)], raw(root,frame,0,"ar1"))
        result["calibration"] = cal
        if trees is None:
            result["failure"] = ("no_matching_tree" if cal["unmatched_zones"]
                                 else "nonunique_tree")
            return result
        observed = native(out,cfg)
        holdout = validate(root,frames,observed,trees)
    result.update(holdout=holdout,passed=holdout["different_rows"] == 0,
                  failure="holdout_mismatch" if holdout["different_rows"] else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("results",type=Path)
    args = parser.parse_args()
    try:
        report = run(args.candidate,args.results)
    except (ValueError,RuntimeError,TypeError,KeyError,IndexError,OSError,FloatingPointError) as e:
        # Never echo a malformed payload or private path into a shared report.
        report = dict(passed=False,formal=False,device_execution=False,
                      failure="invalid_evidence_or_arithmetic",error_type=type(e).__name__)
        if isinstance(e,RuntimeError) and str(e).startswith("TokenWeave diagnostic: "):
            report["reason"] = str(e)
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
