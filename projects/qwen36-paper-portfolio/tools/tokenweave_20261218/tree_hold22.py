"""Frozen TP4 native BF16 geometry holdout. CPU-only plan and release audit.

python3 -B tree_hold22.py C > tw22-hold-plan.json
python3 -B tree_hold22.py C OWNER/results

No fitting or row swaps. The device sees only unmodified prefixes of Q32
step 48 layer 19. The old 7312 rejection remains separate and unchanged.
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
import tree_cross22 as cross
from tree_cross22 import check,ex,model,EDGES,SOURCE

HERE = Path(__file__).resolve().parent
WIDTHS = (7306,7318,7310,7311)
TESTS,CONTROLS = WIDTHS[:2],WIDTHS[2:]
FORMULAS = ("original","tp4_k128","tp4_k64")
CASES = tuple(f"{dst}_n{n}" for _,dst in EDGES for n in WIDTHS)


def boundaries(n,formula):
    check(formula in FORMULAS, "unknown hypothesis")
    if formula == "original":
        return model.boundaries(n)
    k = 128 if formula == "tp4_k128" else 64
    quarter = n*model.WIDTH//4
    step = (quarter+3*k-1)//(3*k)*k
    check(quarter*4 == n*model.WIDTH and step*2 < quarter, "TP4 geometry")
    return tuple(q*quarter+j*step for q in range(4) for j in range(3))+(4*quarter,)


def matrix_hashes(inputs,trees,n):
    """Reuse exact identical interiors. Only a moved cut changes the tree.

    Move a cut right -> left tree now owns that interval, and vice versa.
    Each alternative starts from an independent copy of the old prediction.
    No device data enters this routine.
    """
    check(model.geometry(inputs) >= n and len(trees) == 12, "prefix geometry")
    old = model.predict([x[:n] for x in inputs],trees,"identity")
    cuts = boundaries(n,"original")
    stamps = {"original":sha256(old).hexdigest()}
    for key in FORMULAS[1:]:
        new = boundaries(n,key)
        result = old.flatten()
        last = 0
        for j in range(1,12):
            lo,hi = sorted((cuts[j],new[j]))
            check(last < lo and hi < n*model.WIDTH, "overlapping boundary corrections")
            last = hi
            if lo != hi:
                tree = trees[j-1 if new[j] > cuts[j] else j]
                result[lo:hi] = model.evaluate(tree,[model.unpack(x.reshape(-1)[lo:hi]) for x in inputs])
        stamps[key] = sha256(result).hexdigest()
    return stamps


def protocol():
    source = {m.__name__:ex.sha(Path(m.__file__)) for m in
              (cross,model,ex,ex.row,ex.row.base,ex.runner,ex.runner.tw_inputs,ex.runner.tw_capture)}
    source.update({name:ex.sha(HERE/name) for name in ("tree_hold22.py","tree_hold22.sh")})
    return dict(test=list(TESTS),controls=list(CONTROLS),formulas=list(FORMULAS),
                cuts={str(n):{f:list(boundaries(n,f)) for f in FORMULAS} for n in WIDTHS},
                scripts=source,mode="true",capture=model.PIN,tree_receipt=cross.TRAIN,
                case_order=list(CASES),placement="identity prefixes, independent O and Down",
                selection="unique exact all eight; both controls must match all three",
                request_replay=False,full_model_attribution=False,performance=False)


def discriminate(predictions):
    check(set(predictions) == set(CASES), "incomplete plan")
    for _,dst in EDGES:
        for n in WIDTHS:
            p = predictions[f"{dst}_n{n}"]
            check(set(p) == set(FORMULAS) and all(re.fullmatch("[0-9a-f]{64}",h) for h in p.values()),
                  "prediction digests")
            check(len(set(p.values())) == (3 if n in TESTS else 1), "uninformative holdout")


def plan(root):
    cfg,frame,trees = cross.plan(root)
    require = protocol()
    outputs,inputs = {},{}
    for src,dst in EDGES:
        data = [model.raw(root,frame,r,src) for r in range(4)]
        inputs[src] = [sha256(x).hexdigest() for x in data]
        for n in WIDTHS:
            outputs[f"{dst}_n{n}"] = matrix_hashes(data,trees,n)
        del data
    discriminate(outputs)
    job = dict(protocol=require,frame={k:frame[k] for k in ("step","layer","rows","metadata")},
               cross_plan=cfg["pin"],env=cfg["env"],inputs=inputs,predictions=outputs)
    job["pin"] = ex.identity(job)
    return job


def load_plan(root,out,pin):
    check(not root.is_symlink() and root.name == "candidate" and root.parent.name == model.CAPTURE,
          "wrong frame archive")
    path = out/"plan.json"
    check(not path.is_symlink(), "linked plan")
    job = ex.read(path)
    check(job["pin"] == pin == ex.identity({k:v for k,v in job.items() if k != "pin"})
          and job["protocol"] == protocol(), "plan digest or code drift")
    f = job["frame"]
    check((f["step"],f["layer"],f["rows"]) == SOURCE and len(f["metadata"]) == 4
          and job["env"][ex.KEY] == "true" and job["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3",
          "wrong capture or environment")
    discriminate(job["predictions"])
    return job


def hardware(t,dist,inputs,rank):
    source = t.from_numpy(inputs.view(np.int16)).view(t.bfloat16).to(f"npu:{rank}")
    result = {}
    for n in WIDTHS:
        x = source[:n].clone()
        check(x.dtype == t.bfloat16 and x.is_contiguous() and x.data_ptr() != source.data_ptr(),
              "collective input")
        dist.all_reduce(x)
        result[n] = sha256(ex.bf16_bits(t,x,n)).hexdigest()
        del x
    return result


def worker(root,out,pin):
    rank = int(os.environ["RANK"])
    check(out.name == "true" and 0 <= rank < 4
          and os.environ["WORLD_SIZE"] == os.environ["LOCAL_WORLD_SIZE"] == "4"
          and int(os.environ["LOCAL_RANK"]) == rank and os.getenv("TORCHELASTIC_RESTART_COUNT") == "0"
          and os.getenv(ex.KEY) == "true" and os.getenv("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3",
          "TP4 owner scope")
    ex.runner.tw_inputs.private(out)
    receipt = out/f"rank-{rank}.json"
    check(not receipt.exists(), "stale output")
    job = load_plan(root,out.parent,pin)
    expected = job["env"]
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
    record = dict(pin=pin,rank=rank,pid=os.getpid(),physical=physical,backend="hccl",
                  torch=str(torch.__version__),torch_npu=ex.NPU,inputs={},observed={})
    dist.init_process_group("hccl",init_method="env://",timeout=timedelta(seconds=150))
    try:
        record["env"] = {k:os.getenv(k) for k in ex.runner.tw_capture.ENV}
        check(record["env"] == expected and dist.get_backend() == "hccl"
              and dist.get_rank() == rank and dist.get_world_size() == 4, "environment or communicator")
        # No model initialization or tree computation. model.raw verifies this rank's
        # input against the frozen metadata before transferring it to the device.
        with torch.inference_mode():
            for src,dst in EDGES:
                inp = model.raw(root,job["frame"],rank,src)
                record["inputs"][src] = sha256(inp).hexdigest()
                check(record["inputs"][src] == job["inputs"][src][rank], "prefix source changed")
                hashes = hardware(torch,dist,inp,rank)
                record["observed"].update({f"{dst}_n{n}":h for n,h in hashes.items()})
                del inp
                print(rank,dst,"four native sums complete",flush=True)
        check({k:os.getenv(k) for k in ex.runner.tw_capture.ENV} == expected, "changed environment")
    finally:
        dist.destroy_process_group()
    with receipt.open("x") as fp:
        json.dump(record,fp,sort_keys=True,allow_nan=False)


def assess(job,records):
    predicted = job["predictions"]
    discriminate(predicted)
    check(len(records) == 4 and len({r["pid"] for r in records}) == 4
          and len({r["torch"] for r in records}) == 1, "TP workers")
    observed = records[0]["observed"]
    check(set(observed) == set(CASES) and all(re.fullmatch("[0-9a-f]{64}",h) for h in observed.values()),
          "observation coverage")
    for i,r in enumerate(records):
        check((r["rank"],r["physical"]) == (i,i+2) and r["pid"] > 0
              and r["env"] == job["env"] and r["env"][ex.KEY] == "true"
              and r["torch_npu"] == ex.NPU and r["backend"] == "hccl"
              and r["pin"] == job["pin"]
              and r["inputs"] == {src:job["inputs"][src][i] for src,_ in EDGES}, "rank identity")
        check(r["observed"] == observed, "rank outputs differ")
    scores = {}
    for key in FORMULAS:
        bad = [label for label in CASES if observed[label] != predicted[label][key]]
        scores[key] = dict(passed=not bad,matched=len(CASES)-len(bad),failed=bad)
    matches = [f for f in FORMULAS if scores[f]["passed"]]
    controls = all(observed[f"{dst}_n{n}"] == predicted[f"{dst}_n{n}"]["original"]
                   for n in CONTROLS for _,dst in EDGES)
    passed = controls and len(matches) == 1
    failure = None if passed else ("control_mismatch" if not controls else
                                   "no_matching_geometry" if not matches else "ambiguous_geometry")
    return dict(passed=passed,failure=failure,controls_exact=controls,scores=scores,
                unique_exact_formula=matches[0] if passed else None,observed=observed,
                pin=job["pin"],matrix_count=len(CASES),compared_rows=sum(WIDTHS)*len(EDGES),
                compared_words=sum(WIDTHS)*len(EDGES)*model.WIDTH,identical_tp_ranks=4,
                verdict_scope="frozen SHA-256 predictions on native prefix reductions",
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
    if pending:
        job = load_plan(root,out,pending)
    else:
        job = plan(root)
        check(load_plan(root,out,job["pin"]) == job, "prelaunch predictions changed")
    folder = out/"true"
    ex.runner.tw_inputs.private(folder)
    files = [folder/f"rank-{i}.json" for i in range(4)]
    check(set(folder.iterdir()) == set(files)
          and all(not p.is_symlink() for p in files), "unexpected worker files")
    payloads = [f.read_bytes() for f in files]
    report = assess(job,[json.loads(data) for data in payloads])
    report.update(plan_sha256=ex.sha(out/"plan.json"),ranks_sha256=[sha256(b).hexdigest() for b in payloads],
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
                  else plan(args.candidate))
    except (ValueError,RuntimeError,TypeError,KeyError,IndexError,OSError,FloatingPointError) as e:
        report = dict(passed=False,failure="invalid_evidence_or_arithmetic",
                      error_type=type(e).__name__,performance=False,full_model_attribution=False)
        if isinstance(e,RuntimeError) and str(e).startswith("TokenWeave diagnostic: "):
            report["reason"] = str(e)
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    return 0 if report.get("passed",True) else 2


if __name__ == "__main__":
    sys.exit(main())
