"""S68. TP4 stream-local vector budget on the HCCL/AddNorm producer stream.

One dedicated side stream for Z, default side for C. No main stream limit,
device limit, new kernel or changes to the GEMMs or collective sequence.
The API only controls the user stream. HCCL can use its own streams.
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
MODE = "side68"
NAMES = {"C": "goz", "Z": "goz_"+MODE}


def parent():
    # Execute only a private module. The separate S41 directory is not on
    # sys.path. S41 checks the original chain and selective layout sources.
    root = Path(os.environ.get("Q38_SIDE68_PARENT", HOME))
    if root.is_symlink() or not root.is_dir():
        raise ValueError("S41 directory")
    for name, pin in (("joint41_owner.sh", OWNER), ("joint41.py", JOINT)):
        path = root/name
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing "+name)
        body = path.read_bytes()
        if sha256(body).hexdigest() != pin:
            raise ValueError("wrong "+name)
    mod = ModuleType("side68_joint")
    mod.__file__ = str(path.resolve())
    exec(compile(body, mod.__file__, "exec"), vars(mod))
    return mod


j = parent()
m, check = j.m, j.check

VECTOR = 12
CONFIG = "54d996c86df2814b13c65ce45baaccab7c2368044bf423866e573013a0993087"


def source(text, mode):
    check(mode == MODE, "side policy")
    # Keep the entire computation including the producer waits. Require the
    # actual residual, HCCL and normalization path to receive the bound stream.
    anchor = '        for i, select in enumerate(selectors):\n            x = t.index_select(d["x"], 0, select)'
    guard = ('        if stream is not d["_stream68"]:\n'
             '            raise ValueError("unbound side stream")\n')
    return m.edit(text, anchor, guard+anchor)


def normalized(record):
    keys = ("cube_core_num","vector_core_num")
    check(set(record)==set(keys) and all(type(record[k]) is int for k in keys), "limit schema")
    return [record[k] for k in keys]


def validate(proof):
    check(set(proof)=={"before","after","closed","restored","separate","vector","used"}
          and proof["separate"] is True and proof["vector"]==VECTOR and proof["used"]==["C","Z"],
          "stream receipts")
    before, after = proof["before"],proof["after"]
    for state in (before,after,proof["closed"],proof["restored"]):
        check(len(state)==3 and all(len(v)==2 and all(type(x) is int for x in v) for v in state),
              "limit values")
    check(after==proof["closed"] and before==proof["restored"] and before[:2]==after[:2]
          and before[1]==before[2] and before[2][1]!=VECTOR
          and after[2]==[before[2][0],VECTOR], "wrong resource limits")


def budget(api, main, control, invoke):
    side = api.Stream()
    check(main!=control and main!=side and side!=control,"stream aliases")
    def limits():
        return [normalized(api.get_stream_limit(s)) for s in (main,control,side)]
    before = limits()
    check(before[1]==before[2] and (before[2][1]<=0 or before[2][1]>VECTOR),
          "unexpected existing resource policy")
    proof = dict(before=before,separate=True,vector=VECTOR,used=[])
    try:
        api.set_stream_limit(side,vector_num=VECTOR)
        proof["after"] = limits()
        check(proof["after"]==before[:2]+[[before[2][0],VECTOR]], "stream limit inactive")
        row = invoke(side,proof["used"])
        api.synchronize()
        proof["closed"] = limits()
    finally:
        api.reset_stream_limit(side)
    proof["restored"] = limits()
    validate(proof)
    return row,proof


def private_bind(side, used):
    # No changes to the shared module or process group. The packing operation
    # also uses the selected stream, outside each timed interval.
    text = inspect.getsource(m.bind)
    text = m.edit(text,"    for arm,flow in flows.items():",
                  """    original = stream
    for arm,flow in flows.items():
        stream = side if arm == "Z" else original
        used.append(arm)""")
    text = m.edit(text,"        entries[arm]=(state,ar,norm,order,k,stream)",
                  """        state["_stream68"] = stream
        entries[arm]=(state,ar,norm,order,k,stream)""")
    ns = dict(vars(m),side=side,used=used)
    exec(compile(text,"<bind68>","exec"),ns)
    return ns["bind"]


def engine():
    j.MODES, j.source, j.schedule, j.tracer = (MODE,), source, m.schedule, lambda:m.trace
    lib = j.engine(MODE)
    configure, kernels, review, proxy = lib.configure, lib.kernels, lib.review, lib.m

    def build(prev,geom,formats,policies,origin):
        check(policies == NAMES,"layout")
        cfg = configure(prev,geom,formats,policies,origin)
        check(cfg["same_weights"] is True and cfg["ba_logical"] is True and
              cfg["ba_executed"] is False and cfg["ar_pieces"]==6 and
              cfg["threshold_both_clocks_ms"]==.261 and
              cfg["gate"]==dict(wins=7,positive_median_by_order=True,no_regular_peak_growth=True),
              "protocol drift")
        for name in ("side68.py","side68_owner.sh"):
            path=HOME/name
            check(path.is_file() and not path.is_symlink(),"helper integrity")
            cfg["sources"][name]=j.sha(path)
        cfg.update(stage=MODE, joint_plan=cfg.pop("pin"), vector=VECTOR,
                   torch_npu_config=CONFIG, resource_target="Z user side stream only",
                   collective_internal_stream_limits_unknown=True,
                   variants={a:j.identity([cfg["program_sha256"][a],policy,cfg["sources"]])
                             for a,policy in NAMES.items()})
        cfg["pin"]=j.identity(cfg)
        return cfg

    def wrap(cfg,geom,step,rank,receipt):
        def scoped(index):
            def run(t,dist,d,stream,norm):
                def invoke(side, used):
                    functions = m.instantiate(kernels,m=j.Proxy(proxy,bind=private_bind(side,used)))
                    fn = functions(cfg,geom,step,rank,receipt)[index]
                    return fn(t,dist,d,stream,norm)
                val,proof = budget(t.npu,t.npu.current_stream(),stream,invoke)
                receipt["stream68"] = proof
                return val
            return run
        return scoped(0), scoped(1)

    def verify(out,cfg):
        result = review(out,cfg)
        check(len(result["active_layouts"])==32,"resource coverage")
        for row in result["active_layouts"]:
            validate(row["stream68"])
        result.update(resource_arms_verified=32,device_limit_changed=False,
                      hccl_internal_streams_observed=False)
        return result

    lib.configure,lib.kernels,lib.review = build,wrap,verify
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
        check(doc["exact_chain_checks"] == 2272 and doc["config"]["stage"] == "side68"
              and doc["comparison"] == "goz_side68_vs_goz", "incomplete S68 comparison")
        doc.update(no_service_credit=True, candidate=MODE, screening_passed=doc["passed_frames"] == 4)
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
