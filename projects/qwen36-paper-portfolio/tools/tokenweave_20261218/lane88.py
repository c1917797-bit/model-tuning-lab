"""S88. O2 SUM on a private HCCL communicator plus S61's earlier GateUp.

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
MODE = "lane88"
NAMES = {"C": "goz", "Z": "goz_"+MODE}


def parent():
    # Execute only a private module. The separate S41 directory is not on
    # sys.path. S41 checks the original chain and selective layout sources.
    root = Path(os.environ.get("Q38_LANE88_PARENT", HOME))
    if root.is_symlink() or not root.is_dir():
        raise ValueError("S41 directory")
    for name, pin in (("joint41_owner.sh", OWNER), ("joint41.py", JOINT)):
        path = root/name
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing "+name)
        body = path.read_bytes()
        if sha256(body).hexdigest() != pin:
            raise ValueError("wrong "+name)
    mod = ModuleType("lane88_joint")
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


BUFFER = 32
ANCHOR = '            y = ar(a)\n'
OVERLAP = '''            if i == 2 and stage == "1":
                lane = d["_lane88"]
                with t.npu.stream(lane):
                    lane.wait_event(ready)
                    lane.wait_event(pending[0]["done"])
                    try:
                        y = ar(a)
                    finally:
                        tail88 = record()
                        stream.wait_event(tail88)
            else:
                y = ar(a)
'''


def source(text, mode):
    check(mode == MODE, "lane policy")
    z = m.edit(m.edit(text, ORIGINAL, MOVED), ANCHOR, OVERLAP)
    check(m.edit(m.edit(z, OVERLAP, ANCHOR), MOVED, ORIGINAL) == text, "nonlocal lane change")
    return z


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
    lane = t.npu.Stream()
    check(lane != stream and lane != t.npu.current_stream(), "lane alias")
    before = int(t.npu.mem_get_info(rank)[0])
    opts = npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    opts.hccl_config = {"hccl_buffer_size": BUFFER}
    aux = dist.new_group(ranks=[0,1,2,3],backend="hccl",timeout=timedelta(seconds=150),pg_options=opts)
    ranks = dist.get_process_group_ranks(aux)
    check(ranks == [0,1,2,3] and dist.get_rank(aux)==rank and aux is not world,"aux rank order")
    second = wake(aux)
    after = int(t.npu.mem_get_info(rank)[0])
    check(second != base and before > 0 and after > 0,"communicator or memory")
    proof = dict(rank=rank, members=ranks, base=base, second=second, before=before, after=after,
                 free_delta_bytes=before-after, requested_buffer_mib=BUFFER)
    return lane, aux, proof


def audit_lane(x, rank, phase):
    proof=x["resources"]
    expected = 1 if phase=="untimed_validation" else (m.N+1)*m.BURST
    check(phase in ("untimed_validation","paired") and
          x["cycles"]==expected and x["counts"]==[5*expected,expected] and
          proof["members"]==[0,1,2,3] and proof["rank"]==rank and
          proof["requested_buffer_mib"]==BUFFER and proof["base"]!=proof["second"] and
          all(len(proof[k])==64 and int(proof[k],16)>=0 for k in ("base","second")) and
          min(proof["before"],proof["after"])>0 and
          proof["free_delta_bytes"]==proof["before"]-proof["after"], "lane evidence")


def private_bind(t,dist,stream,lane,aux,counts):
    check(lane!=stream and lane!=t.npu.current_stream(), "stream identities")
    def select(y):
        alternate = t.npu.current_stream()==lane
        index = counts[0]+counts[1]
        check(alternate==(index%6==2), "only third SUM uses private lane")
        counts[int(alternate)] += 1
        if alternate:
            dist.all_reduce(y,group=aux)
        else:
            dist.all_reduce(y)
        return y
    text = m.edit(inspect.getsource(m.bind),
                  "        entries[arm]=(state,ar,norm,order,k,stream)",
                  """        if arm=="Z":
            state["_lane88"]=lane
        entries[arm]=(state,select if arm=="Z" else ar,norm,order,k,stream)""")
    ns = dict(vars(m),lane=lane,select=select)
    exec(compile(text,"<lane88.bind>","exec"),ns)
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
    if cut["policy"] == NAMES["C"]:
        return ref
    # First six launches are O and SUM. Swap D0/SUM with G1/S1 only.
    return ref[:8]+ref[10:12]+ref[8:10]+ref[12:]


def tracer():
    trace = inspect.getsource(m.trace)
    trace = m.edit(trace, '        fields["act"].append(y)',
                   '        calls.append(["act",len(y)])\n        fields["act"].append(y)')
    namespace = dict(vars(m), schedule=schedule)
    exec(compile(trace, "<lane88.trace>", "exec"), namespace)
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
        for name in ("lane88.py", "lane88_owner.sh"):
            path = HOME/name
            check(path.is_file() and not path.is_symlink(), "invalid S88 helper")
            cfg["sources"][name] = j.sha(path)
        cfg.update(stage="lane88", joint_plan=cfg.pop("pin"),
                   mlp_issue=dict(C="G0 S0 D0 G1 S1 D1 G2 S2 D2", Z="G0 S0 G1 S1 D0 D1 G2 S2 D2"),
                   aux_sum="O2 only",requested_buffer_mib=BUFFER,observed_activation_calls=True, stored_outputs_used_for_inference=False,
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
                lane,aux,proof = handles[0]
                counts = [0,0]
                fn = private_bind(t,dist,stream,lane,aux,counts)
                pair = m.instantiate(kernels,m=j.Proxy(proxy,bind=fn))
                answer = pair(cfg,geom,step,rank,receipt)[index](t,dist,d,stream,norm)
                note = dict(resources=proof, counts=counts, cycles=sum(counts)//6)
                receipt["lane88"] = note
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
            x=record["lane88"]
            audit_lane(x,r,record["phase"])
            check(seen.setdefault(str(r),x["resources"])==x["resources"], "group changed")
        check(len(seen)==4,"required four ranks")
        result.update(comm_resources=seen,per_rank_z_private_calls=364,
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
        check(doc["exact_chain_checks"] == 2272 and doc["config"]["stage"] == "lane88"
              and doc["comparison"] == "goz_lane88_vs_goz", "incomplete S88 comparison")
        doc.update(no_service_credit=True, candidate=MODE, screening_passed=doc["passed_frames"] == 4)
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
