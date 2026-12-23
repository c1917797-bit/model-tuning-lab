"""S81. TokenWeave projection-chain screen. S38 weight policy in both arms.
Compare three against four pieces under the original TP4 gates. No service,
attention, GDN state or throughput credit. No changes to the installed stack.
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
MODE = "trial81"
NAMES = {"C": "goz", "Z": "goz_"+MODE}


def parent():
    # Execute only a private module. The separate S41 directory is not on
    # sys.path. S41 checks the original chain and selective layout sources.
    root = Path(os.environ.get("Q38_TRIAL81_PARENT", HOME))
    if root.is_symlink() or not root.is_dir():
        raise ValueError("S41 directory")
    for name, pin in (("joint41_owner.sh", OWNER), ("joint41.py", JOINT)):
        path = root/name
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing "+name)
        body = path.read_bytes()
        if sha256(body).hexdigest() != pin:
            raise ValueError("wrong "+name)
    mod = ModuleType("trial81_joint")
    mod.__file__ = str(path.resolve())
    exec(compile(body, mod.__file__, "exec"), vars(mod))
    return mod


j = parent()
m, check = j.m, j.check

import quad81 as q
import flow81


def programs(layout):
    original,pins,route=m.j.programs(layout)
    n=layout["rows_examined"]
    raw=Path(original["A"].__file__).read_bytes()
    check(sha256(raw).hexdigest()==j.xy.LEAN,"parent source")
    anchor='            if packed_out and key == "res2":'
    body=m.edit(raw.decode(),anchor,m.MERGE+anchor)
    check(sha256(body.encode()).hexdigest()==pins["C"]==flow81.PARENT,"control pin")
    check(layout["pieces"]==[layout["k"],layout["k"],n-2*layout["k"]],"original cut")
    route_z,inv=q.describe(n)
    z,pin=flow81.compile_variant(body,route_z)
    proof=q.certify(n)
    control=original["C"]
    check(control.reference is z.reference is j.xy.base.control,"control implementation")
    crows,cinv=control.permutations(n,layout["k"])
    rows,rev=z.permutations(n,q.K)
    check(cinv!=rev and rev==inv and proof["crossing_rows"]==layout["crossing_rows"] and
          j.identity([crows,cinv])==layout["order_sha256"]==route["selector_sha"] and
          [crows[i] for i in cinv]==[rows[i] for i in rev]==list(range(n)),"row cover")
    cut=dict(route_z,k=q.K,rows_examined=n,crossing_rows=proof["crossing_rows"],
             order_sha256=j.identity([rows,rev]),mismatches=0,delta=None,policy=NAMES["Z"])
    return dict(C=control,Z=z),dict(C=pins["C"],Z=pin),route,cut


def engine():
    j.MODES=(MODE,)
    lib=j.engine(MODE)
    # Take the checked GOZ selection and shared packing logic only.
    # No S41 tail fusion, side-stream cap or equal-width assumption.
    core=m.instantiate(j.base.configure,sources=lib.sources)

    def build(prev,geom,formats,policies,origin):
        check(policies==NAMES,"policy")
        cfg=core(prev,geom,formats,policies,origin)
        parent=cfg.pop("pin")
        pins=None
        for arms in cfg["layouts"].values():
            _,src,route,cut=programs(arms["C"])
            check(arms["C"]["logical"]==route["logical"] and
                  src["C"]==cfg["parent_core_sha256"]!=src["Z"] and
                  (pins is None or pins==src),"geometry binding")
            pins=src
            arms["Z"]=cut
        for name in ("trial81.py","trial81_owner.sh","flow81.py","quad81.py","cross26.py"):
            cfg["sources"][name]=j.sha(HOME/name)
        cfg["sources"].update({"joint41.py":JOINT,"joint41_owner.sh":OWNER})
        cfg.update(stage=MODE,mode=MODE,parent_plan=parent,
                   program_sha256=pins,same_weights=True,ar_pieces={"C":6,"Z":8},
                   tail_changed=True,inner_timing_events=False,
                   variants={a:j.identity([pins[a],NAMES[a],cfg["sources"]]) for a in NAMES},
                   scope="TP4 Q32 projection, reduction and residual chain. No BA execution.")
        cfg["pin"]=j.identity(cfg)
        return cfg

    def transplant(fn,old,new,**args):
        body=m.edit(inspect.getsource(fn),old,new)
        ns=dict(fn.__globals__,**args)
        exec(compile(body,"<trial81>","exec"),ns)
        return ns[fn.__name__]

    bind=transplant(m.bind,'(idx[:first],idx[first:2*k],idx[2*k:])',
                    'idx.split(cut["pieces"])')
    trace=transplant(m.trace,'len(fields["ar1"])<3','len(fields["ar1"])<len(cut["pieces"])')
    lib.m=j.Proxy(m,bind=bind,trace=trace,schedule=m.schedule)
    raw=inspect.getsource(j.base.kernels)
    prior=raw[raw.index("        flows,pins,route="):raw.index("    fields=Proxy")]
    lib.kernels=transplant(j.base.kernels,prior,'''        flows,pins,route,cut=resolve81(layout)
        cuts=cfg["layouts"][str(layout["rows_examined"])]
        c=cuts["C"]
        check(pins==cfg["program_sha256"] and c["pieces"]==layout["pieces"] and
              c["logical"]==route["logical"] and c["order_sha256"]==layout["order_sha256"]
              and cuts["Z"]==cut,"route change")
        return flows,cfg["variants"],cuts
''',m=lib.m,resolve81=programs)
    lib.configure=build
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
        check(doc["exact_chain_checks"] == 2272 and doc["config"]["stage"] == "trial81"
              and doc["comparison"] == "goz_trial81_vs_goz", "incomplete S81 comparison")
        doc.update(no_service_credit=True, candidate=MODE, screening_passed=doc["passed_frames"] == 4)
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
