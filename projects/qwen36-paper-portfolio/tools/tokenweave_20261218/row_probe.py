"""Intervene on row placement in frozen, stateless TP4 projection chains only."""
import argparse
import json
from pathlib import Path
import depth_replay as base
from depth_replay import runner, identity, sha, read, check

HERE = Path(__file__).resolve().parent
MODES = ("identity", "within", "shift2", "quarter")
FIELDS = runner.tw_stream.FIELDS


def rows(n, mode):
    check(mode in MODES and n >= 96, "invalid placement")
    order = list(range(n))
    if mode == "within":
        for j in range(12):
            lo = (n*j+11)//12
            hi = (n*(j+1))//12
            order[lo:hi] = reversed(order[lo:hi])
    if mode in ("shift2", "quarter"):
        m = 2 if mode == "shift2" else n//4
        order = order[m:] + order[:m]
    check(sorted(order)==list(range(n)), "not a permutation")
    return order


def plan(root, rank=None):
    prev, frames = base.plan(root, rank)
    cfg = dict(sources={**prev["sources"], **{n:sha(HERE/n) for n in
                ("row_probe.py", "row_owner.sh")}}, capture=prev["plan_sha"],
               modes=list(MODES), fields=list(FIELDS), projection_only=True,
               lean_outputs=list(base.FIELDS), performance=False)
    cfg["pin"] = identity(cfg)
    return cfg, frames


def counts(t, actual, reference):
    check(actual.shape==reference.shape and actual.dtype==reference.dtype==t.bfloat16,
          "tensor shape or precision")
    check(bool((t.isfinite(actual) & t.isfinite(reference)).all().item()), "nonfinite")
    mask = actual.view(t.int16) != reference.view(t.int16)
    # Row counts are sufficient. Keep raw values and token identities off disk.
    return int(mask.any(dim=1).int().sum().item())


def test_frame(t, dist, d, stream, norm):
    n = len(d["x"])
    device = d["x"].device
    k = ((n+23)//24)*12
    split = base.control.indices(t, device, n, k)
    result = dict(trace="placement", samples=[])

    def ar(y):
        dist.all_reduce(y)
        return y

    def reduce_copy(y):
        return ar(y.clone())

    for mode in MODES:
        ids = t.tensor(rows(n, mode), dtype=t.long, device=device)

        def take(key):
            return t.index_select(d[key], 0, ids)

        inputs = {**d, "x":take("x"), "res":take("res")}
        # Clone before the in-place collective to keep the pre-reduction O and Down.
        ref = base.control.compute(t, inputs, reduce_copy, norm, trace=True)
        changed = {key:counts(t, ref[key], take(key)) for key in FIELDS}
        # These two interventions use independent, fixed captured inputs to the
        # collective. The second probe cannot inherit a drift from the first.
        isolated = {dst:counts(t, ar(take(src)), take(dst))
                    for src,dst in (("o","ar1"),("down","ar2"))}
        candidate = base.lean.compute(t, inputs, ar, norm, split, k, stream)
        failed = runner.failed(t, candidate, ref, base.FIELDS)
        del candidate, ref, inputs
        result["samples"].append(dict(mode=mode, changed=changed,
                                      isolated=isolated, lean_failed=failed))
        good = not failed and (mode!="identity" or not any((*changed.values(),*isolated.values())))
        if ar(t.tensor([int(good)], dtype=t.int32, device=device)).item()!=4:
            return result
    result["complete"] = True
    return result


def summarize(geom, workers):
    step, layer, n = geom
    check(len(workers)==4, "rank count")
    for f in workers:
        check((f["step"],f["layer"],f["rows"])==geom and f["complete"] is True
              and [x["mode"] for x in f["samples"]]==list(MODES), "frame or coverage")
    summary = {}
    for j,mode in enumerate(MODES):
        arms = [f["samples"][j] for f in workers]
        for x in arms:
            check(not x["lean_failed"] and x["lean_failed"]==[] and set(x["changed"])==set(FIELDS)
                  and set(x["isolated"])=={"ar1","ar2"}, "lean or fields")
            for counts_per_op in (x["changed"],x["isolated"]):
                check(all(type(v) is int and 0<=v<=n and (mode!="identity" or v==0)
                          for v in counts_per_op.values()), "invalid count or identity drift")
        def bounds(key, name):
            values = [x[key][name] for x in arms]
            return [min(values),max(values)]
        summary[mode] = dict(moved=sum(i!=p for i,p in enumerate(rows(n,mode))),
                             changed={k:bounds("changed",k) for k in FIELDS},
                             isolated={k:bounds("isolated",k) for k in ("ar1","ar2")})
    return dict(step=step, layer=layer, n=n, placements=summary)


def audit(root,out):
    cfg,_ = plan(root)
    check(read(out.parent/"exit_code")==0, "owner failed")
    runner.tw_inputs.private(out)
    paths = [out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(not p.is_symlink() for p in paths), "files")
    reports = [read(p) for p in paths]
    for i,r in enumerate(reports):
        check((r["rank"],r["physical"])==(i,i+2) and r["config"]==cfg
              and len(r["frames"])==len(runner.FRAMES), "rank or source mismatch")
    frames = [summarize(g,[r["frames"][i] for r in reports]) for i,g in enumerate(runner.FRAMES)]
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=frames,
                lean_output_checks=len(frames)*4*len(MODES)*len(base.FIELDS),
                full_model_attribution=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    a = p.parse_args()
    if a.out is None and a.pin is None:
        obj = plan(a.candidate)[0] if a.results is None else audit(a.candidate,a.results)
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
    else:
        check(a.out is not None and a.pin and not a.results, "invalid mode")
        runner.plan=plan
        runner.test_frame=test_frame
        runner.run(a.candidate,a.out,a.pin)
