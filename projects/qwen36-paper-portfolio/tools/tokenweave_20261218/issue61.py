"""S61 TP4 issue-order screen. Use issue61_owner.sh with a fresh MAIN owner.

Both arms keep C's individual GEMMs, reductions and S38 weight storage.
Only the second GateUp and SwiGLU move before Down0. This measures a
projection chain, never attention, GDN, BA, the model or service throughput.
"""
import argparse
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from types import ModuleType

HOME = Path(__file__).resolve().parent
JOINT = "abe0c54f3ed3b909afa8006d5fd3e8ea325d0d9bcbc241e2ff866aabe7856249"
OWNER = "b723a285438f0072cdfc1ce15f121f8c8bd062f0cf7617475296311eaecec540"
MODE = "issue61"
NAMES = {"C": "goz", "Z": "goz_"+MODE}


def parent():
    # Execute only a private module. The separate S41 directory is not on
    # sys.path. S41 checks the original chain and selective layout sources.
    root = Path(os.environ.get("Q38_ISSUE61_PARENT", HOME))
    if root.is_symlink() or not root.is_dir():
        raise ValueError("S41 directory")
    for name, pin in (("joint41_owner.sh", OWNER), ("joint41.py", JOINT)):
        path = root/name
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing "+name)
        body = path.read_bytes()
        if sha256(body).hexdigest() != pin:
            raise ValueError("wrong "+name)
    mod = ModuleType("issue61_joint")
    mod.__file__ = str(path.resolve())
    exec(compile(body, mod.__file__, "exec"), vars(mod))
    return mod


j = parent()
m, check = j.m, j.check

ORIGINAL = '''        for i in range(3):
            h = acquire(i)
            mark(f"mlp.{i}.start")
            up = linear(h["value"], d["wup"])
            activation = t.ops.npu.npu_swiglu(up)
            del up
            a = linear(activation, d["wd"])
            del activation
            mark(f"mlp.{i}.end")
            enqueue(i, "2", a, h["residual"])
            del a
'''

# Neither an extra cat nor a merged GEMM. Keep just the first activation
# alive until its Down consumes it. Each producer still has the original
# stream fence in enqueue(), including the lifetime of AddNorm's output.
MOVED = '''        h = acquire(0)
        mark("mlp.0.start")
        up = linear(h["value"], d["wup"])
        first = t.ops.npu.npu_swiglu(up)
        del up
        h = acquire(1)
        mark("mlp.1.start")
        up = linear(h["value"], d["wup"])
        second = t.ops.npu.npu_swiglu(up)
        del up
        a = linear(first, d["wd"])
        del first
        mark("mlp.0.end")
        enqueue(0, "2", a, pending[0]["residual"])
        del a
        a = linear(second, d["wd"])
        del second
        mark("mlp.1.end")
        enqueue(1, "2", a, pending[1]["residual"])
        del a
''' + ORIGINAL.replace("range(3)", "(2,)")


def source(text, mode):
    check(mode == MODE, "unknown issue policy")
    result = m.edit(text, ORIGINAL, MOVED)
    check(m.edit(result, MOVED, ORIGINAL) == text, "nonlocal MLP change")
    return result


def schedule(cut):
    k, middle, last = cut["pieces"]
    check(k == middle and k > 0 and last > 0 and cut["policy"] in NAMES.values(),
          "bad three-piece schedule")
    # Include SwiGLU in the untimed trace so a second Up cannot be
    # mistaken for a second completed activation.
    ref = [[op, n] for group in (("wo", "ar"), ("wup", "act", "wd", "ar"), ("wq",))
           for n in cut["pieces"] for op in group]
    check([x for x in ref if x[0] != "act"] == m.schedule(cut), "S41 schedule drift")
    if cut["policy"] == NAMES["C"]:
        return ref
    # First six launches are O and SUM. Swap D0/SUM with G1/S1 only.
    return ref[:8]+ref[10:12]+ref[8:10]+ref[12:]


def tracer():
    trace = inspect.getsource(m.trace)
    trace = m.edit(trace, '        fields["act"].append(y)',
                   '        calls.append(["act",len(y)])\n        fields["act"].append(y)')
    namespace = dict(vars(m), schedule=schedule)
    exec(compile(trace, "<issue61.trace>", "exec"), namespace)
    return namespace["trace"]


def engine():
    # The unmodified S41 programs() still rebuilds and pins C from join25
    # and checks the 12-zone geometry, inverse selector and both arm hashes.
    j.MODES, j.source, j.schedule, j.tracer = (MODE,), source, schedule, tracer
    lib = j.engine(MODE)
    configure = lib.configure

    def build(prev, geom, formats, policies, origin):
        check(policies == NAMES, "issue layout drift")
        cfg = configure(prev, geom, formats, policies, origin)
        check(cfg["same_weights"] is True and cfg["ba_logical"] is True and
              cfg["ba_executed"] is False and cfg["ar_pieces"] == 6 and
              cfg["threshold_both_clocks_ms"] == .261 and
              cfg["gate"] == dict(wins=7, positive_median_by_order=True,
                                  no_regular_peak_growth=True), "frozen protocol")
        for name in ("issue61.py", "issue61_owner.sh"):
            path = HOME/name
            check(path.is_file() and not path.is_symlink(), "invalid S61 helper")
            cfg["sources"][name] = j.sha(path)
        cfg.update(stage="issue61", joint_plan=cfg.pop("pin"),
                   mlp_issue=dict(C="G0 S0 D0 G1 S1 D1 G2 S2 D2", Z="G0 S0 G1 S1 D0 D1 G2 S2 D2"),
                   observed_activation_calls=True, stored_outputs_used_for_inference=False,
                   variants={arm:j.identity([cfg["program_sha256"][arm], policy, cfg["sources"]])
                             for arm, policy in NAMES.items()})
        cfg["pin"] = j.identity(cfg)
        return cfg
    lib.configure = build
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    lib = engine()
    params = ("goz", MODE, args.screen)
    if args.out:
        check(args.pin and not args.results, "run needs frozen plan")
        lib.run(args.candidate, args.out, args.pin, *params)
        return
    check(bool(args.results) == bool(args.pin), "audit requires frozen plan")
    if not args.results:
        doc = lib.plan(args.candidate, *params)[0]
    else:
        doc = lib.audit(args.candidate, args.results, args.pin, *params)
        check(doc["exact_chain_checks"] == 2272 and doc["config"]["stage"] == "issue61"
              and doc["comparison"] == "goz_issue61_vs_goz", "incomplete S61 comparison")
        doc.update(no_service_credit=True, candidate=MODE, screening_passed=doc["passed_frames"] == 4)
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
