"""S119. Request AIV only for the six data SUMs in the candidate.

The default group still handles barriers and validation. This tests the
requested policy with determinism enabled, not hardware engine selection.

TP4 projection-chain diagnostic, independent of production. The two sides
reuse S38 resident weights. The second communicator stays alive throughout
the paired run. Its residency is reported separately from per-call peaks.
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
MODE = "lane119"
NAMES = {"C": "goz", "Z": "goz_"+MODE}


def parent():
    # Execute only a private module. The separate S41 directory is not on
    # sys.path. S41 checks the original chain and selective layout sources.
    root = Path(os.environ.get("Q38_LANE119_PARENT", HOME))
    if root.is_symlink() or not root.is_dir():
        raise ValueError("S41 directory")
    for name, pin in (("joint41_owner.sh", OWNER), ("joint41.py", JOINT)):
        path = root/name
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing "+name)
        body = path.read_bytes()
        if sha256(body).hexdigest() != pin:
            raise ValueError("wrong "+name)
    mod = ModuleType("lane119_joint")
    mod.__file__ = str(path.resolve())
    exec(compile(body, mod.__file__, "exec"), vars(mod))
    return mod


j = parent()
m, check = j.m, j.check

MODE_ID = 3  # HcclCommConfig.hcclOpExpansionMode in the target headers


def source(text, mode):
    check(mode == MODE, "private SUM policy")
    return m.edit(text, "    idx, inv = order",
                  '    if d.get("_private119") is not True:\n'
                  '        raise ValueError("unbound private SUM")\n    idx, inv = order')


def resources(t, dist, stream, rank):
    from datetime import timedelta
    import torch_npu as npu
    check(dist.get_world_size()==4 and dist.get_rank()==rank and
          dist.get_backend()=="hccl" and os.environ.get("HCCL_DETERMINISTIC")=="true",
          "wrong world")
    device = t.device("npu", rank)
    def wake(group):
        x = t.tensor([rank+1], dtype=t.int32, device=device)
        dist.all_reduce(x, group=group)
        check(x.item()==10, "group sentinel")
        t.npu.synchronize()
        name = group._get_backend(device).get_hccl_comm_name(rank)
        check(isinstance(name, str) and name, "communicator")
        return sha256(name.encode()).hexdigest()
    world = dist.group.WORLD
    base = wake(world)
    check(stream != t.npu.current_stream() and not os.getenv("HCCL_OP_EXPANSION_MODE"),
          "keep the default group and the original two streams")
    before = int(t.npu.mem_get_info(rank)[0])
    opts = npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    opts.hccl_config = {"hccl_op_expansion_mode": MODE_ID}
    check(opts.hccl_config["hccl_op_expansion_mode"] == MODE_ID, "private options")
    aux = dist.new_group(ranks=[0,1,2,3],backend="hccl",timeout=timedelta(seconds=150),pg_options=opts)
    ranks = dist.get_process_group_ranks(aux)
    check(ranks == [0,1,2,3] and dist.get_rank(aux)==rank and aux is not world,"aux rank order")
    second = wake(aux)
    after = int(t.npu.mem_get_info(rank)[0])
    check(second != base and before > 0 and after > 0,"communicator or memory")
    proof = dict(rank=rank, members=ranks, base=base, second=second, before=before, after=after,
                 free_delta_bytes=before-after, requested_expansion=MODE_ID,engine_confirmed=False)
    return aux, proof


def audit_lane(x, rank, phase):
    proof=x["resources"]
    expected = 1 if phase=="untimed_validation" else (m.N+1)*m.BURST
    check(phase in ("untimed_validation","paired") and
          x["cycles"]==expected and x["counts"]==[6*expected,6*expected] and
          proof["members"]==[0,1,2,3] and proof["rank"]==rank and
          proof["requested_expansion"]==MODE_ID and proof["engine_confirmed"] is False and proof["base"]!=proof["second"] and
          all(len(proof[k])==64 and int(proof[k],16)>=0 for k in ("base","second")) and
          min(proof["before"],proof["after"])>0 and
          proof["free_delta_bytes"]==proof["before"]-proof["after"], "lane evidence")


def private_bind(t,dist,stream,aux,counts):
    def make_ar(index):
        def reduce(y):
            counts[index]+=1
            if index:
                dist.all_reduce(y,group=aux)
            else:
                dist.all_reduce(y)
            return y
        return reduce
    text = m.edit(inspect.getsource(m.bind),
                  "        entries[arm]=(state,ar,norm,order,k,stream)",
                  """        state["_private119"]=arm=="Z"
        entries[arm]=(state,make_ar(int(arm=="Z")),norm,order,k,stream)""")
    ns = dict(vars(m),make_ar=make_ar)
    exec(compile(text,"<lane119.bind>","exec"),ns)
    return ns["bind"]


def schedule(cut):
    k, middle, last = cut["pieces"]
    check(k == middle and k > 0 and last > 0 and cut["policy"] in NAMES.values(),
          "bad three-piece schedule")
    # Include SwiGLU in the untimed trace so a second Up cannot be
    # mistaken for a second completed activation.
    ref = [[op, n] for group in (("wo", "ar"), ("wup", "act", "wd", "ar"), ("wq",))
           for n in cut["pieces"] for op in group]
    check([x for x in ref if x[0] != "act"] == m.schedule(cut), "S41 schedule drift")
    return ref


def tracer():
    trace = inspect.getsource(m.trace)
    trace = m.edit(trace, '        fields["act"].append(y)',
                   '        calls.append(["act",len(y)])\n        fields["act"].append(y)')
    namespace = dict(vars(m), schedule=schedule)
    exec(compile(trace, "<lane119.trace>", "exec"), namespace)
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
        for name in ("lane119.py", "lane119_owner.sh"):
            path = HOME/name
            check(path.is_file() and not path.is_symlink(), "invalid S119 helper")
            cfg["sources"][name] = j.sha(path)
        cfg.update(stage="lane119", joint_plan=cfg.pop("pin"),
                   mlp_issue=dict(C="G0 S0 D0 G1 S1 D1 G2 S2 D2", Z="G0 S0 D0 G1 S1 D1 G2 S2 D2"),
                   aux_sum="all six Z SUMs",requested_expansion=MODE_ID,engine_confirmed=False,observed_activation_calls=True, stored_outputs_used_for_inference=False,
                   variants={arm:j.identity([cfg["program_sha256"][arm], policy, cfg["sources"]])
                             for arm, policy in NAMES.items()})
        cfg["pin"] = j.identity(cfg)
        return cfg
    kernels, review, proxy = lib.kernels,lib.review,lib.m
    handles = []

    def wrap(cfg,geom,step,rank,receipt):
        def scoped(index):
            def run(t,dist,d,stream,norm):
                if not handles:
                    handles.append(resources(t,dist,stream,rank))
                aux,proof = handles[0]
                counts = [0,0]
                fn = private_bind(t,dist,stream,aux,counts)
                pair = m.instantiate(kernels,m=j.Proxy(proxy,bind=fn))
                answer = pair(cfg,geom,step,rank,receipt)[index](t,dist,d,stream,norm)
                note = dict(resources=proof, counts=counts, cycles=sum(counts)//12)
                receipt["lane119"] = note
                if answer.get("complete"):
                    audit_lane(note,rank,answer["phase"])
                return answer
            return run
        return scoped(0), scoped(1)

    def verify(out,cfg):
        result = review(out,cfg)
        seen = {}
        check(len(result["active_layouts"])==32,"resource coverage")
        for record in result["active_layouts"]:
            r=record["rank"]
            x=record["lane119"]
            audit_lane(x,r,record["phase"])
            check(seen.setdefault(str(r),x["resources"])==x["resources"], "group changed")
        check(len(seen)==4,"required four ranks")
        result.update(comm_resources=seen,per_rank_z_private_calls=2184,
                      residency_charged_to_regular_peak=False,service_eligibility=False)
        return result

    lib.configure, lib.kernels, lib.review = build,wrap,verify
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
        check(doc["exact_chain_checks"] == 2272 and doc["config"]["stage"] == "lane119"
              and doc["comparison"] == "goz_lane119_vs_goz", "incomplete S119 comparison")
        doc.update(no_service_credit=True, candidate=MODE, screening_passed=doc["passed_frames"] == 4)
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
