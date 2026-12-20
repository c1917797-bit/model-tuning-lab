"""Frozen 2x2 HCCL true intervention using native Q32 step 48 TP4 O and Down.

No request is replayed. Only the two batch lengths and the START offsets
of two observed final prefill chunks motivate this layout analogy.
Beside tree22.py: python3 -B tree_cross22.py C [OWNER/results].
"""
import argparse
from datetime import timedelta
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import tree22 as model
from tree22 import ex, check

HERE = Path(__file__).resolve().parent
TRAIN = "1b7d5c191654b8713620329f449725e0b1207836bd812c60718303573aea82cc"
CODE = "019c54fbce8c840a0914167816c113475b1132d2ff1eebc26a1443c331780ca4"
SOURCE = (48,19,7722)
WIDTHS = (7314,7312)
POSITIONS = (18,7184)
PROBE, PARTNER = POSITIONS
CASES = tuple((n,p) for n in WIDTHS for p in POSITIONS)
LABELS = tuple(f"n{n}_p{p}" for n,p in CASES)
EDGES = (("o","ar1"),("down","ar2"))
BITS = np.array([bin(i).count("1") for i in range(256)],dtype=np.uint8)


def frozen():
    path = HERE/"tw22-tree-audit.json"
    check(not path.is_symlink() and ex.sha(Path(model.__file__)) == CODE, "tree source")
    payload = path.read_bytes()
    check(sha256(payload).hexdigest() == TRAIN, "tree report digest")
    report = json.loads(payload)
    cal, hold = report["calibration"], report["holdout"]
    check(report["passed"] is True and report["capture_pin"] == model.PIN
          and report["source_sha256"] == CODE and report["strict_receipt_sha256"] == model.VERDICT
          and (cal["step"],cal["layer"],cal["rows"]) == model.CAL
          and (cal["source"],cal["mode"],cal["unique_zones"]) == ("o","identity",12)
          and (hold["cases"],hold["rows"],hold["different_rows"]) == (31,227392,0),
          "unqualified calibration")
    allowed = {json.dumps(t):t for t in model.TREES}
    trees = []
    for z,item in enumerate(cal["zones"]):
        check(item["zone"] == z and item["matches"] == 1 and len(item["trees"]) == 1,
              "nonunique tree")
        trees.append(allowed[json.dumps(item["trees"][0])])
    check(len(trees) == 12, "missing zones")
    return tuple(trees)


def plan(root, rank=None):
    check(not root.is_symlink() and root.name == "candidate" and root.parent.name == model.CAPTURE,
          "wrong frame archive")
    previous, frames = ex.plan(root,rank)
    check(previous["pin"] == model.PIN and previous["native_env"][ex.KEY] == "true",
          "strict22 capture or deployment drift")
    frame, = [f for f in frames if (f["step"],f["layer"],f["rows"]) == SOURCE]
    trees = frozen()
    cfg = dict(strict22_plan=model.PIN, env=previous["native_env"], source_frame=list(SOURCE),
               scripts={name:ex.sha(HERE/name) for name in ("tree_cross22.py","tree_cross22.sh")},
               tree_report=TRAIN,tree_code=CODE,edges=dict(EDGES),mode="true",probe=PROBE,
               labels=list(LABELS),placement="truncate tail, swap only rows 18 and 7184 for p7184",
               origin="Q32 captured projection inputs",analogy=dict(
                   native_chunk_start=[7314,18],candidate_chunk_start=[7312,7184],chunk_length=128),
               request_replay=False,full_model_attribution=False,performance=False)
    cfg["pin"] = ex.identity(cfg)
    return cfg,frame,trees


def order(n,p):
    check((n,p) in CASES, "non-frozen treatment")
    ids = np.arange(n,dtype=np.int64)
    ids[PROBE],ids[p] = p,PROBE
    return ids


def restore(bits,p):
    # This swap is self-inverse. The caller owns a fresh result matrix.
    if p != PROBE:
        bits[[PROBE,p]] = bits[[p,PROBE]]
    return bits


def counts(left,right):
    check(left.ndim == 2 and left.shape == right.shape and left.dtype == right.dtype == np.uint16,
          "comparison ABI")
    words = bits = rows = 0
    for start in range(0,len(left),256):
        diff = left[start:start+256] ^ right[start:start+256]
        if not diff.any():
            continue
        moved = diff != 0
        rows += int(moved.any(axis=1).sum())
        changed = diff[moved]
        words += len(changed)
        bits += int(BITS[changed.view(np.uint8)].sum())
    return dict(compared_rows=len(left),compared_words=int(left.size),
                changed_rows=rows,changed_words=words,changed_bits=bits)


def contrast(x,y):
    # Rows were restored to logical order. Discard only the unmatched tail.
    n = min(len(x),len(y))
    full = counts(x[:n],y[:n])
    focus = counts(x[PROBE:PROBE+1],y[PROBE:PROBE+1])
    other = counts(x[PARTNER:PARTNER+1],y[PARTNER:PARTNER+1])
    return dict(common=full,probe=focus,partner=other,
                other_changed_rows=full["changed_rows"]-focus["changed_rows"]-other["changed_rows"])


def evidence(outputs):
    check(len(outputs) == 4 and all(bits.shape == (n,model.WIDTH)
          for bits,(n,p) in zip(outputs,CASES)), "four output geometries")
    a,b,c,d = outputs
    pairs = {key:contrast(outputs[i],outputs[j]) for key,i,j in (
             ("position_at_7314",0,1),("position_at_7312",2,3),
             ("width_at_18",0,2),("width_at_7184",1,3),
             ("native_vs_candidate_layout",0,3),("opposite_diagonal",1,2))}
    # Difference between the two position interventions' *bit-flip masks*.
    # This is not subtraction of floating-point values or a latency effect.
    n = min(WIDTHS)
    pairs["position_bitflip_interaction"] = contrast(a[:n]^b[:n],c[:n]^d[:n])
    return dict(matrix_sha256={k:sha256(x).hexdigest() for k,x in zip(LABELS,outputs)},
                comparisons=pairs,position_sensitive=all(pairs[k]["probe"]["changed_words"] > 0
                    for k in ("position_at_7314","position_at_7312")),
                probe_invariant_to_width=all(pairs[k]["probe"]["changed_words"] == 0
                    for k in ("width_at_18","width_at_7184")),
                probe_same_position_bitflips=pairs["position_bitflip_interaction"]["probe"]["changed_bits"] == 0,
                unaffected_rows_intact=all(pairs[k]["other_changed_rows"] == 0
                    for k in ("position_at_7314","position_at_7312")))


def predictions(inputs,trees):
    """Use only the frozen 7200-row O model. Never inspect a hardware output to set a cut."""
    check(model.geometry(inputs) == SOURCE[2], "source height")
    for n,p in CASES:
        indices = order(n,p)
        bits = model.predict([x[indices] for x in inputs],trees,"identity")
        yield restore(bits,p)


def compare_prediction(outputs, expected):
    checks = {}
    for key,actual,ref in zip(LABELS,outputs,expected):
        checks[key] = dict(full=counts(actual,ref),
                           probe=counts(actual[PROBE:PROBE+1],ref[PROBE:PROBE+1]),
                           prediction_sha256=sha256(ref).hexdigest())
    check(len(checks) == 4, "incomplete prediction")
    return checks


def hardware(t,dist,inputs,rank):
    # Copy one rank's real input once. Each treatment selects into new storage.
    source = t.from_numpy(inputs.view(np.int16)).view(t.bfloat16).to(f"npu:{rank}")
    result = []
    for n,p in CASES:
        ids = t.from_numpy(order(n,p)).to(source.device)
        x = t.index_select(source,0,ids)
        check(x.dtype == t.bfloat16 and x.is_contiguous() and x.data_ptr() != source.data_ptr(),
              "collective input")
        dist.all_reduce(x)
        actual = ex.bf16_bits(t,x,n).view(np.uint16)
        result.append(restore(actual,p))
        del x,ids
    check(np.array_equal(ex.bf16_bits(t,source,len(inputs)).view(np.uint16),inputs),
          "source modified")
    return result


def worker(root,out,pin):
    rank = int(os.environ["RANK"])
    check(out.name == "true" and 0 <= rank < 4 and os.environ["WORLD_SIZE"] == os.environ["LOCAL_WORLD_SIZE"] == "4"
          and int(os.environ["LOCAL_RANK"]) == rank and os.getenv("TORCHELASTIC_RESTART_COUNT") == "0"
          and os.getenv(ex.KEY) == "true" and os.getenv("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3",
          "TP4 owner scope")
    ex.runner.tw_inputs.private(out)
    receipt = out/f"rank-{rank}.json"
    check(not receipt.exists(), "stale output")
    cfg,frame,trees = plan(root,rank)
    check(cfg["pin"] == pin, "source changed after plan")
    expected = cfg["env"]
    for k in ex.runner.tw_capture.ENV:
        if k not in (ex.KEY,"ASCEND_RT_VISIBLE_DEVICES"):
            if expected[k] is None:
                os.environ.pop(k,None)
            else:
                os.environ[k] = expected[k]
    check(version("torch-npu") == ex.NPU, "unqualified torch-npu")
    import torch
    import torch_npu  # noqa: F401
    from torch import distributed as dist
    torch.npu.set_device(rank)
    physical = ex.runner.tw_capture.physical(rank)
    check(physical == rank+2, "wrong physical mapping")
    record = dict(config=cfg,rank=rank,pid=os.getpid(),physical=physical,backend="hccl",
                  torch=str(torch.__version__),torch_npu=ex.NPU,inputs={},observed={})
    retained = {}
    dist.init_process_group("hccl",init_method="env://",timeout=timedelta(seconds=150))
    try:
        record["env"] = {k:os.getenv(k) for k in ex.runner.tw_capture.ENV}
        check(record["env"] == expected and dist.get_backend() == "hccl"
              and dist.get_rank() == rank and dist.get_world_size() == 4, "environment or communicator")
        with torch.inference_mode():
            for src,dst in EDGES:
                inp = model.raw(root,frame,rank,src)
                record["inputs"][src] = sha256(inp).hexdigest()
                outputs = hardware(torch,dist,inp,rank)
                if rank == 0:
                    retained[dst] = outputs
                record["observed"][dst] = evidence(outputs)
                del inp,outputs
                print(rank,dst,"four native sums complete",flush=True)
        check({k:os.getenv(k) for k in ex.runner.tw_capture.ENV} == expected, "changed environment")
    finally:
        dist.destroy_process_group()
    if rank == 0:
        # All ranks' native matrix digests must match during the independent audit.
        # Rank 0 alone computes exact bit and word discrepancies, without new RAW.
        record["predicted"] = {}
        for src,dst in EDGES:
            x = [model.raw(root,frame,r,src) for r in range(4)]
            record["predicted"][dst] = compare_prediction(retained.pop(dst),predictions(x,trees))
            del x
    with receipt.open("x") as fp:
        json.dump(record,fp,sort_keys=True,allow_nan=False)


def verify_counts(d,n):
    r,w,b = (d["changed_"+k] for k in ("rows","words","bits"))
    check((d["compared_rows"],d["compared_words"]) == (n,n*model.WIDTH)
          and all(type(v) is int for v in (r,w,b))
          and 0 <= r <= n and r <= w <= r*model.WIDTH and w <= b <= 16*w, "diff counter")


def assess(cfg,records,root=None,frame=None,trees=None):
    check(len(records) == 4 and len({r["pid"] for r in records}) == 4
          and len({r["torch"] for r in records}) == 1, "TP workers")
    observed = records[0]["observed"]
    predicted = records[0]["predicted"]
    check(set(observed) == set(predicted) == set(dict(EDGES).values()), "edge coverage")
    for i,r in enumerate(records):
        check((r["rank"],r["physical"]) == (i,i+2) and r["pid"] > 0
              and r["env"] == cfg["env"] and r["env"][ex.KEY] == "true"
              and r["torch_npu"] == ex.NPU and r["backend"] == "hccl"
              and r["config"] == cfg and ("predicted" in r) == (i == 0)
              and set(r["inputs"]) == set(dict(EDGES)), "rank identity")
        check(r["observed"] == observed, "rank outputs differ")
    totals = dict.fromkeys(("compared_rows","compared_words","changed_rows",
                            "changed_words","changed_bits"),0)
    errors = []
    for src,dst in EDGES:
        obs = observed[dst]
        pred = predicted[dst]
        check(set(obs["matrix_sha256"]) == set(pred) == set(LABELS), "case coverage")
        misses = []
        for key,(n,p) in zip(LABELS,CASES):
            item = pred[key]
            verify_counts(item["full"],n)
            verify_counts(item["probe"],1)
            exact = item["full"]["changed_words"] == 0
            check(exact == (item["prediction_sha256"] == obs["matrix_sha256"][key])
                  and all(item["probe"][k] <= item["full"][k] for k in totals), "prediction receipt")
            if not exact:
                misses.append(key)
            for k in totals:
                totals[k] += item["full"][k]
        if misses:
            errors.append(dict(edge=dst,reason="tree_prediction_mismatch",cases=misses))
        if not obs["unaffected_rows_intact"]:
            errors.append(dict(edge=dst,reason="swap_affected_other_rows"))
        if root is not None:
            # After release repeat the full prediction from authenticated original inputs.
            inputs = [model.raw(root,frame,r,src) for r in range(4)]
            check(all(sha256(x).hexdigest() == r["inputs"][src]
                      for x,r in zip(inputs,records)), "worker input drift")
            expected = evidence(list(predictions(inputs,trees)))
            check(expected["matrix_sha256"] == {k:v["prediction_sha256"] for k,v in pred.items()},
                  "frozen predictions changed")
            if not misses:
                check(expected == obs, "restored layout contrasts changed")
            del inputs
    return dict(passed=not errors,failures=errors,observed=observed,predicted=predicted,
                totals=totals,unique_matrices=8,identical_tp_ranks=4,
                verdict_scope="exact reduction predictions and untouched rows; effects are observations",
                request_replay=False,full_model_attribution=False,performance=False)


def audit(root,out,pending=None):
    ex.runner.tw_inputs.private(out)
    code,log = out/"true.rc",out/"true.log"
    check(not code.is_symlink() and not log.is_symlink(), "linked receipt")
    status = ex.read(code)
    if status != 0 or re.search(
            r"(?im)HCCL_DETERMINISTIC.{0,180}(?:not support|unsupported|invalid|ignor|fallback)"
            r"|(?:not support|unsupported|invalid|ignor|fallback).{0,180}HCCL_DETERMINISTIC",
            log.read_text(errors="replace")):
        return dict(passed=False,failure="native_runtime_or_setting",status=status,
                    log_sha256=ex.sha(log),performance=False,full_model_attribution=False)
    folder = out/"true"
    ex.runner.tw_inputs.private(folder)
    files = [folder/f"rank-{i}.json" for i in range(4)]
    check(set(folder.iterdir()) == set(files)
          and all(not p.is_symlink() for p in files), "unexpected worker files")
    payloads = [f.read_bytes() for f in files]
    records = [json.loads(data) for data in payloads]
    if pending:
        cfg = records[0]["config"]
        check(pending == cfg["pin"] == ex.identity({k:v for k,v in cfg.items() if k != "pin"}),
              "invalid owner pin")
        report = assess(cfg,records)
    else:
        cfg,frame,trees = plan(root)
        report = assess(cfg,records,root,frame,trees)
    report.update(config=cfg,ranks_sha256=[sha256(b).hexdigest() for b in payloads],
                  log_sha256=ex.sha(log),status=status)
    if not pending:
        check(ex.read(out.parent/"exit_code") == (0 if report["passed"] else 2), "owner state")
        check(ex.read(out/"verdict.json") == report, "owner verdict drift")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("results",type=Path,nargs="?")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--pending",action="store_true")
    args = parser.parse_args()
    if args.out:
        check(args.pin and not args.pending and not args.results, "invalid worker arguments")
        worker(args.candidate,args.out,args.pin)
        return 0
    check(bool(args.pin) == args.pending and (args.results or not args.pending), "invalid mode")
    try:
        report = (audit(args.candidate,args.results,args.pin) if args.results
                  else plan(args.candidate)[0])
    except (ValueError,RuntimeError,TypeError,KeyError,IndexError,OSError,FloatingPointError) as e:
        report = dict(passed=False,failure="invalid_evidence_or_arithmetic",
                      error_type=type(e).__name__,performance=False,full_model_attribution=False)
        if isinstance(e,RuntimeError) and str(e).startswith("TokenWeave diagnostic: "):
            report["reason"] = str(e)
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    return 0 if report.get("passed",True) else 2


if __name__ == "__main__":
    sys.exit(main())
