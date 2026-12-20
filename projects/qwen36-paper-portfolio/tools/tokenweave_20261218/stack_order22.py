"""Replay a native observer's first-seen input order once on the measured ALT22+VTC stack.

Run beside natural22.py. Pass {plan,run,audit} {32768,65536} --helpers D/pressure02,
--frozen FILE for 65536, and --owner MAIN_DIR only for audit. MAIN launches run.
Only an input digest ordering goes to the API. No output steering, no timing claim.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import natural22 as nat
from natural22 import private, base, free, check, digest, read, depth, ordered

HERE = Path(__file__).resolve().parent
PINS = {**nat.PINS,
        "natural22.py":"d17cc3d53603d97d7525db689229026b8604763c5d073fdb11abc9395ef21955",
        "free21.py":"14cded8ec93dcb7608148cc85dfcb0039d9e6190f99fe32857ba0762865c8245",
        "audit_wave_depth.py":"99f2e8b56d4f1757e62205e7f67b37f6834cab714e07058450fb25e4d362d361",
        "wave_depth_entry.py":"e030ee32e6acd137a69f95204b697566806d3ef3d2a3bf1fb69dac72078fabff",
        "wave22.py":"4bb4b849ae747ca132561768ad90a9195f68aeeb1a9239cf932ee6c4d90e907e"}
COVER = "b9f519351b6210362ccb3d5e0b691e255aec435422924e9f31524ebcae02f158"
VTC = "5a92ed2a9d703891aa7a68c85611062672d7d1e823eda7f5a76ef9f54a74cfb3"
SHORT = "1224d5a8e12d7d57caa1e02688a137cf4f5190c732a678c7cc7bedb6c7c3a1f9"
STACK = "bc29b8d5f1f6aa7289caff9b97c73b444a6da08bb077d601f4cdee16c6332873"
AUDIT = "6dc3816af77b09a9f1fd21a724e68e11c7f5b65450fa159c93bb6a7cf15bd303"
NATIVE64 = "tw22-na.SlzDKwOY"
RECEIPT64 = "748c80f3544eaeca63532d14549c36aacd7d50191e8e46e43d5b7e309ebd4a8c"
Q32, Q64 = 32768, 65536


def coverage_helper():
    directory = HERE if (HERE/"stack22_coverage.py").is_file() else HERE.parent/"tw22paper"
    check(digest(directory/"vtc22_coverage.py") == VTC, "VTC auditor")
    sys.path.insert(0,str(directory))
    try:
        mod = base.q64.load(directory/"stack22_coverage.py", COVER)
    finally:
        sys.path.pop(0)
    check(Path(mod.base.__file__).resolve() == (directory/"vtc22_coverage.py").resolve(),
          "shadowed coverage module")
    return mod


stack = coverage_helper()
SITE = stack.SITE
sha = stack.base.sha
blob = stack.base.blob


def deployment(folder):
    check(folder.is_dir() and not folder.is_symlink(), "stack directory")
    raw = blob(folder/"LEAN_VARIANT.json")
    check(sha(raw) == STACK, "stack manifest")
    doc = json.loads(raw)
    check(doc["stack22_parent"] == SHORT and doc["measure_buffers"] == 6
          and doc["measure_host_depth"] == 2, "wrong stack")
    for name,pin in {**SITE,"q64_audit.py":AUDIT}.items():
        check(doc["files"][name] == pin == sha(blob(folder/name)), "stack drift "+name)
    return base.q64.load(folder/"q64_audit.py", AUDIT)


def open_native(helpers, length, frozen):
    check(length in (Q32,Q64) and (length == Q64) == bool(frozen), "length or frozen")
    for name,pin in PINS.items():
        check(digest(HERE/name) == pin, "entry drift "+name)
    if length == Q32:
        # Use the same Aobs as free21 before its optional ALT shadow is attached.
        import free21
        ctx = base.setup(helpers, length, None)
        receipt = helpers.parent/"tw19obs"/"tw19-obs32b-audit.json"
        check(digest(receipt) == free21.CONTROL_REPORT, "Q32 reference digest")
        arm = free.obs.arm(ctx,ctx.scope/free21.CONTROL_OWNER,"Aobs")
        initial = None
    else:
        ctx = free.setup(helpers,frozen)
        receipt = HERE/"tw22-na-audit.json"
        check(digest(receipt) == RECEIPT64, "Q64 reference digest")
        arm,initial = free.inspect(ctx,ctx.scope/NATIVE64,"Aobs")
        check(read(receipt)["trace_sha256"] == initial["trace_sha256"], "Q64 first trace")
    check(read(receipt)["Aobs"] == json.loads(json.dumps(arm["summary"])), "native replay drift")
    return ctx, arm, initial, digest(receipt)


def spec(role,length):
    check(role == "Bobs" and length in (Q32,Q64), "Bobs only")
    doc = base.spec(role,length)
    doc["plugins"].insert(1,dict(key="q38_wave",module="tw_wave",files=["tw_wave.py"],
                                  env={"Q38_WAVE":"$TRACE"}))
    # tw_capture.py belongs to the observer's private site and is shared.
    doc["plugins"][-1]["files"] = [f for f in SITE if f != "tw_capture.py"]
    return doc


def configure(ctx, a, initial, receipt, deploy):
    ctx.inspector = deployment(deploy)
    keys = nat.sequence(a["layout"],map(nat.tw_wave.content,ctx.prompts))
    window = nat.render(keys)
    observer = blob(HERE/"tw_observe.py")
    if ctx.length == Q64:
        observer = free.first.render(observer)
    check(sha(observer) == (free.RENDER if ctx.length == Q64 else PINS["tw_observe.py"]),
          "observer source")
    bodies = {"tw_wave.py":window,"tw_observe.py":observer}

    class Site:
        def __truediv__(self,key):
            if key in bodies:
                return SimpleNamespace(read_bytes=lambda:bodies[key])
            check(key in SITE, "unknown module")
            return deploy/key

    ctx.mp = SimpleNamespace(stage=private(ctx.mp.stage,HERE=Site()))
    ctx.rendered = {**SITE,**{k:sha(v) for k,v in bodies.items()}}
    arm = a["summary"]
    ctx.binding = dict(source=arm["owner"],source_report=receipt,source_plan=arm["plan_sha256"],
                       layout=arm["layout_sha256"],source_trace=arm["trace_sha256"],
                       sse_set_sha256=arm["sse_set_sha256"],window=sha(window),
                       order_sha256=sha("".join(keys).encode()),stack=STACK,
                       first_probe=free.PROBE if initial else None)
    ctx.keys = keys
    ctx.prior = None


def expected(ctx,root,role,port):
    render = private(base.expected,spec=spec,SOURCES=ctx.rendered,__file__=__file__)
    plan,files = render(ctx,root,role,port)
    env = plan["plugin_env"]
    check(plan["plugin_hashes"] == ctx.rendered and env["Q38_WEAVE_MODE"] == "measure"
          and env["Q38_OBSERVE_LENGTH"] == str(ctx.length)
          and env["VLLM_PLUGINS"] == ctx.h.BASE+",q38_observe,q38_wave,q38_weave"
          and plan["simultaneous"] is True, "scope contamination")
    plan.update(free_admission=False,natural_replay=ctx.binding,stack_verification=ctx.prior)
    return plan,files


_run = private(base.run,expected=expected)


def run(ctx):
    check(ctx.prior and ctx.prior["verification_only"], "missing verification")
    _run(ctx,"Bobs")


def receipts(trace, mode, expected_pids=None):
    """Match actual VTC layer IDs, including partial fallback, on all four ranks."""
    folder = trace/"vtc22"
    files = [folder/f"vtc22-{i}.jsonl" for i in range(4)]
    check(not folder.is_symlink() and not trace.is_symlink() and set(folder.iterdir()) == set(files)
          and set(trace.iterdir()) == {folder,*(trace/f"rank-{i}.jsonl" for i in range(4))},
          "rank file inventory")
    events = None
    pids, pins, projection, calls = [], {}, {}, None
    for rank,path in enumerate(files):
        tw = trace/f"rank-{rank}.jsonl"
        raw = blob(tw)
        head,*recs = stack.base.rows(raw)
        pid = head["pid"]
        check(type(pid) is int and pid > 0 and pid not in pids and head["rank"] == rank
              and head["physical"] == rank+2 and head["verify"] is (mode == "verify")
              and head["source"] == SITE["tw_live.py"] and head["core"] == SITE["tw_lean.py"]
              and head["reference"] == SITE["tw_stream.py"] and head["capture"] == SITE["tw_capture.py"]
              and head["buffers"] == 6 and head["restore"] == "select"
              and recs and (calls is None or calls == recs), "TW rank identity")
        calls = recs
        pids.append(pid)
        projection[tw.name] = sha(raw)
        data = blob(path)
        got = stack.check_worker(data,rank,mode,pid)
        check(events is None or events == got, "GDN rank disagreement")
        events = got
        pins[path.name] = sha(data)
    check(expected_pids is None or pids == expected_pids, "unmatched projection/sampler PID")
    pairs = {(",".join(map(str,e["shape"])),i) for e in events for i in e["hits"]}
    check(pairs, "zero direct GDN writes")
    stats = dict(pids=pids,sha256=pins,projection_worker_sha256=projection,steps=len(events),
                 direct_calls=4*sum(len(e["hits"]) for e in events),
                 verified_calls=4*sum(e["checked"] for e in events),
                 completed_steps=sum(len(e["hits"]) == 48 for e in events),
                 fallback_per_rank=dict(sum((Counter(e["fallback"]) for e in events),Counter())),
                 unique_shape_layers=len(pairs))
    return stats, events, calls, pairs


def bind_prior(ctx, root):
    """External verification remains required. Bind exact prior shape/layer pairs, not a Cartesian product."""
    long = ctx.length == Q64
    directory = root/("tw22stack64" if long else "tw22stack")
    tag = "tw22-sv64" if long else "tw22-sv32"
    names = (".json","-coverage.json","-extra.json") if long else (
             "-audit.json","-coverage.json","-input.json")
    files = {tag+s:blob(directory/(tag+s)) for s in names}
    report,coverage,extra = map(json.loads,files.values())
    if long:
        projected = coverage["projection"]
        check(report["plugin_hashes"] == SITE and report["mode"] == "verify"
              and projected["report_sha256"] == sha(files[tag+".json"]), "Q64 binding")
    else:
        projected = report
        check(coverage["projection_sha256"] == sha(files[tag+"-audit.json"]), "Q32 binding")
    name = coverage["owner"]
    check(Path(name).name == name and name.startswith(tag+".")
          and name == projected["owner"] == extra["owner"] == report["owner"]
          and coverage["mode"] == projected["mode"] == "verify" and projected["pins"] == SITE
          and projected["true_same_input_check"] is True
          and extra["manifest_sha256"] == (STACK if long else SHORT), "verification identity")
    owner = ctx.scope/name
    check(not owner.is_symlink() and read(owner/"exit_code") == 0, "unfinished verification")
    stats,_,calls,pairs = receipts(owner/"candidate"/"q38_weave","verify")
    selected = sorted({r["n"] for r in calls})
    n = len(calls)
    check(all(coverage[k] == v for k,v in stats.items() if k != "unique_shape_layers")
          and coverage["direct_calls"] == coverage["verified_calls"] > 0
          and list(stats["projection_worker_sha256"].values()) == extra["trace_sha256"]
          and projected["selected_rows"] == selected and n == projected["eligible_steps"] == extra["verified_steps"]
          and projected["boundary_checks"] == extra["boundary_checks"] == extra["actual_input_checks"] == n*4*189,
          "verification coverage drift")
    for j,r in enumerate(calls,1):
        check(r["step"] == j and r["calls"] == 63 and r["k"] == ((r["n"]+576)//1152)*384
              and r["checks"] == r["input_checks"] == 189 and r["failed"] == r["input_failed"] == [],
              "verification failed")
    ctx.prior = dict(owner=name,files={k:sha(v) for k,v in files.items()},selected_rows=selected,
                     verified_shape_layers=len(pairs),verified_direct=stats["verified_calls"],
                     verification_only=True)
    ctx.covered = pairs


def check_direct(root, arm, length, prior, covered):
    trace = root/"q38_weave"
    pids = [json.loads(blob(root/"q38_observe"/f"sample-{r}.jsonl").splitlines()[0])["pid"]
            for r in range(4)]
    result,events,calls,pairs = receipts(trace,"measure",pids)
    weave = arm["summary"]["weave"]
    check(weave["trace_sha256"] == result["projection_worker_sha256"] and weave["first_hit_only"]
          and len(calls) == weave["observed_steps_per_rank"] == 1
          and not {"checks","input_checks","failed","input_failed"}.intersection(calls[0]),
          "timing/verification confusion")
    # The sampler carries individual query and draft counts. Use these to
    # resolve small ambiguous mixed steps that aggregate logs cannot classify.
    predicted, hits = [], []
    for rows in arm["layout"]:
        p,c,d,g = free.obs.geometry(rows,length)
        size = max(r[2] for r in rows)
        spec_count = sum(r[3] for r in rows)
        if spec_count and size > 2:
            predicted.append((len(rows),c+g,spec_count))
        if p and d and 7168 <= c+g <= 8064 and (c+g)%2 == 0 and size > 256:
            hits.append(c+g)
    check(hits and len(hits) == arm["summary"]["eligible_steps"] and hits[0] == calls[0]["n"]
          and predicted == [(x["requests"],x["scheduled"],x["spec"]) for x in events],
          "sampler and measured worker disagreement")
    missing = sorted(pairs-covered)
    result.update(unverified_shape_layer_count=len(missing),unverified_shapes=sorted({x for x,_ in missing}),
                  selected_rows=sorted(set(hits)),inferred_projection_steps=len(hits),
                  measured_projection_steps_per_rank=len(calls),boundary_checks_in_measure=0)
    return result, sorted(set(hits)-set(prior["selected_rows"]))


def inspect(ctx,owner):
    def workers(root,pins,hits,mode):
        check(mode == "measure" and pins == ctx.rendered, "unknown worker")
        return ctx.inspector.inspect_workers(root,SITE,hits,mode)
    entry = SimpleNamespace(q64=base.q64,expected=expected,VARIANT=STACK)
    svc = SimpleNamespace(inspect_workers=workers,closed=free.obs.svc.closed)
    obs = private(free.obs.arm,entry=entry,svc=svc)
    parse = private(ordered.audit,read_arm=obs,validate=nat.validation(ctx.keys))
    root = owner/"Bobs"
    if ctx.length == Q64:
        arm = private(depth.audit,entry=entry,bind_arm=lambda ctx:parse)(ctx,owner,"Bobs")
        initial = free.first.audit(root,arm)
    else:
        arm = parse(ctx,owner,"Bobs")
        check(not (root/"q38_first22").exists(), "unexpected Q32 probe")
        log = "\n".join((root/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
        arm["summary"]["workspace"] = depth.reserve(log,"Bobs")
        initial = None
    direct,missing = check_direct(root,arm,ctx.length,ctx.prior,ctx.covered)
    return arm,initial,direct,missing


def compare(ctx, a, x, owner):
    b,y,direct,missing = inspect(ctx,owner)
    alignment = nat.align(a,b)
    out = dict(length=ctx.length, role="Bobs", binding=ctx.binding, prior=ctx.prior,
               free_pair=False, ordered_api_only=True, formal=False,numerical_gate_passed=False,
               Aobs=a["summary"],Bobs=b["summary"],alignment=alignment,vtc22=direct,
               uncovered_rows=missing,first_probe=ctx.length == Q64)
    if ctx.length == Q64:
        out["initial"] = free.first.compare(x,y)
        check(set(out["initial"]["first_mismatch_keys"]) ==
              {k for k,v in alignment["http"]["differences"].items() if v["first_difference"] == 1},
              "first choice disagrees with SSE")
        gates = nat.gates(out)
    else:
        check(x is y is None, "Q32 first probe")
        gates = dict(coverage=not missing,layout=alignment["same_layout"],
                     output=alignment["http"]["warm_exact"] == 2 and alignment["http"]["measured_exact"] == 32,
                     events=all(v == n for k,n in (("warm_matches",1024),("measured_matches",16384))
                                for v in alignment[k].values()))
    gates.update(gdn_coverage=not direct["unverified_shape_layer_count"],
                 first_appearance=b["first"] == b["dispatched"] == ctx.keys[2:])
    out.update(gates=gates,replay_exact=all(gates.values()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run","audit"))
    p.add_argument("length",type=int,choices=(Q32,Q64))
    p.add_argument("--helpers",type=Path,required=True)
    p.add_argument("--frozen",type=Path)
    p.add_argument("--owner",type=Path)
    opt = p.parse_args()
    check(bool(opt.owner) == (opt.action=="audit"), "audit requires --owner")
    helpers = opt.helpers.resolve(strict=True)
    frozen = opt.frozen.resolve(strict=True) if opt.frozen else None
    ctx,a,x,receipt = open_native(helpers,opt.length,frozen)
    configure(ctx,a,x,receipt,helpers.parent/"tw22stack64")
    if opt.action == "plan":
        check(base.q64.sha_env(ctx.env) == ctx.env_sha, "base environment")
        plan,_ = expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        result = dict(plan_only=True, length=ctx.length, role="Bobs", binding=ctx.binding,
                      plugins=plan["plugin_hashes"],env=plan["plugin_env"],launcher=plan["launcher_sha"],
                      verification_required_at_run=True,formal=False)
    else:
        bind_prior(ctx,helpers.parent)
        if opt.action == "run":
            run(ctx)
            return
        result = compare(ctx,a,x,opt.owner.resolve(strict=True))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if not result.get("replay_exact",True):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
