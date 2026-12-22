"""One free Q32 Aobs/Bobs diagnostic under MAIN. Never grants admission.

Put this and ingress41.py in a new directory H under D. In both arms:
  PYTHONPATH="$D/tw19wd:$D/tw22paper" python3 -B "$H/free42.py" \
      {plan,run,audit,recheck} {Aobs,Bobs} --helpers "$D/pressure02"
Only audit takes --owner MAIN_OWNER. Start only run via MAIN. Audit Aobs
before running Bobs. An audit mismatch returns 2, recheck verifies the
original decision. Never feed an arrival or token observation to a service.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS

import ingress41 as pump
import q32free27 as q
from q32free27 import OBS,base,c,s,t,check,digest,private,sha
from q64_audit import check_list,closed,read

HERE = Path(__file__).resolve().parent
TRANSPORT = "9b7f741ffd8f73bf983288d7682c0812ca44429b0c9a414d0071fd017e966dde"
SOURCES = {
    **s.PINS, **t.PINS,
    "q32free27.py": "96ae7530729903cf3de0df3ad75788c85f0bf55ffc78e61ba3f9122221e549e7",
    "trace26.py": "02a8482c12a14f36e3bce26fd95580d9bd3807d9ab529d77cd202189b6a4cd92",
    "cross26_order.py": "6b30cc796fd85fdc43bb484646d87266ae320fb7202bcb78e86d377d3a5b9e3b",
    "tw_observe.py": "98c23b009a3acf48a10e667ee0edf218053981ca4433fdb11a9268f2a6b7310e",
    "audit_observe.py": "eb460aaa8eafe66306d4f8a4c7397c411ddc9e3412140309ff44f5b91a04e004",
    "obs_entry.py": "7ecf7ddc0ef0f5e2f128665cd33a0ecab5a0645f556c849dc34a93fbb9371128",
    "q64_live.py": "e9ef7e1246205484079430fcc53853081249a606dd7e57cb6b6790748e7680f9",
    "q64_audit.py": "4d91224c28c40eee0e5d59e54bf9ad5aa157847ddef361b8bb9f7625a2f547e4",
    "free_compare.py": "aac0d79a2a4dcba595741bbcb295e3806f78865d07a4df8001cfb584c9896325",
    "free26_sse.py": "ffce11f2f8b2ff643a7244ba306e3b5977c2557771a355cae7f5e8ce980e2b06",
    "stack_order22.py": "f0d334670c2b527c51d22635a9c6e4f63240b5a38a72d615768f3e2ffca79621",
    "fan21.py": "673852f6f99c60e0b20efefbe71e1cecb0d6b33e26ecde77a31be71dbaa7f317",
}
FIELDS = tuple(OBS.Event._fields)
KEYS = OBS.fc.KEYS


def encoded(value):
    return (json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def once(path,data):
    if path.exists():
        check(not path.is_symlink() and path.read_bytes()==data, "would change "+path.name)
    else:
        with path.open("xb") as out:
            out.write(data)


def sources(directory):
    check(Path(pump.__file__).resolve()==HERE/"ingress41.py" and
          digest(pump.__file__)==TRANSPORT,"wrong transport")
    for name,pin in SOURCES.items():
        path = directory/name
        mod = sys.modules.get(path.stem)
        check(not path.is_symlink() and digest(path)==pin and
              (mod is None or Path(mod.__file__).resolve()==path), "source drift "+name)
    return dict(SOURCES,**{"ingress41.py":TRANSPORT,"free42.py":digest(__file__)})


def collector(original,probe,wire,verifier):
    """The original run_arm.collect imports audit_probe inside the call.

    Supply a private client to that import only while the launcher collects.
    Model workers run in separate processes, no service code is touched.
    """
    def collect(url,rows,out,until):
        pump.control(read(out.parent/"ENTRY_PLAN.json"))
        load = probe.load_transport
        check(sys.modules["audit_probe"] is probe,"shadowed Q32 transport loader")
        with pump.Wire(wire) as client:
            try:
                probe.load_transport = lambda:(client,verifier)
                original(url,rows,out,until)
            finally:
                probe.load_transport = load
        with (out/"INGRESS41.json").open("xb") as file:
            file.write(encoded(client.trace()))
    return collect


def setup(helpers,role):
    d = helpers.parent
    check(helpers.name=="pressure02" and HERE.parent==d and HERE!=helpers and
          q.HERE==d/"tw19wd" and c.PAPER==d/"tw22paper", "dedicated helper directory")
    pins = sources(q.HERE)
    ctx = q.setup(helpers,role)
    check(ctx.scope==d.parent and ctx.length==32768 and len(ctx.prompts)==34 and
          all(len(x)==32768 for x in ctx.prompts) and
          base.q64.sha_env(ctx.env)==ctx.env_sha, "Q32 scope")
    ctx.sources42,ctx.prior = pins,None
    if role=="Bobs":
        c.bind_prior(ctx,d)
        check(ctx.prior["verification_only"] and ctx.prior["verified_direct"]>0,
              "unverified candidate")
    probe = sys.modules["audit_probe"]
    wire,verifier = probe.load_transport()
    check(Path(probe.__file__).resolve()==helpers/"audit_probe.py"
          and Path(ctx.h.__file__).resolve()==helpers/"run_arm.py"
          and digest(wire.__file__)==pump.identity()["wire"]==ctx.pins["timed_c32_client"]
          and wire.INPUT==32768 and wire.request_case.__globals__.get("opener") is wire.opener
          and list(ctx.h.KEYS)==KEYS, "original Q32 transport required")
    ctx.h = NS(**dict(vars(ctx.h),collect=collector(ctx.h.collect,probe,wire,verifier)))
    return ctx


def expected(ctx,root,role,port):
    plan,tree = private(q.expected,__file__=__file__)(ctx,root,role,port)
    plan.update(ingress41=pump.identity(),free_admission=True,sources42=ctx.sources42,
                stack_verification=ctx.prior)
    check(plan["launcher_sha"]==digest(__file__) and
          (role=="Bobs")==bool(ctx.prior) and plan["schedule"]=="free", "launcher")
    pump.control(plan)
    return plan,tree


def annotate(arm,prompts):
    names = {OBS.token_hash(row):key for row,key in zip(prompts,KEYS)}
    order = list(dict.fromkeys(names[r[0]] for frame in arm["layout"] for r in frame))
    check(len(names)==len(order)==len(arm["rows"])==len(arm["events"])==34 and
          order[:2]==KEYS[:2] and set(order)==set(KEYS) and
          all(len(events)==len(case["ids"])==512 for events,case in zip(arm["events"],arm["rows"])),
          "prompt admission or position coverage")
    submits = [r["submit"] for r in arm["rows"][2:]]
    check(len(set(submits))==32,"ambiguous submit clocks")
    # Retrospective only, never used to launch either arm.
    arm["summary"].update(first_seen_worker=order[2:],
                          http_submit_order=[KEYS[i+2] for i in sorted(range(32),key=submits.__getitem__)])


def observed(ctx,owner,role):
    # Reuse q32free27's observer checks without reading the historical outputs
    # used by that script's request-20 numerical investigation.
    def workers(root,pins,hits,mode):
        check(pins==ctx.rendered,"site hashes")
        return c.workers(root,c.SITE,hits,mode)
    entry = NS(q64=base.q64,expected=expected)
    svc = NS(closed=OBS.svc.closed,inspect_workers=workers)
    arm = private(OBS.arm,entry=entry,svc=svc)(ctx,owner,role)
    rows,_ = q.read_trace(ctx,owner,arm)
    annotate(arm,ctx.prompts)
    root = owner/role
    network = pump.recheck(root,arm)
    summary = arm["summary"]
    pins = summary["trace_sha256"]
    check(set(pins)=={f"sample-{r}.jsonl" for r in range(4)} and
          summary["matched_http_tokens"]==17408 and summary["measured_tokens"]==16384,
          "rank or HTTP coverage")
    info = dict(role=role,owner=owner.name,launch=summary["plan_sha256"],
                first_seen_worker=summary["first_seen_worker"],network=network,
                trace_sha256=pins,frames_per_rank=[len(arm["layout"])]*4,
                layout_sha256=summary["layout_sha256"],mixed_steps=summary["mixed_steps"],
                warmup_positions=1024,measured_positions=16384,
                focus="request-20",focus_positions=len(rows),coverage=None)
    if role=="Bobs":
        direct,missing = c.check_direct(root,arm,32768,ctx.prior,ctx.covered)
        info["coverage"] = dict(direct_calls=direct["direct_calls"],missing=missing,
            unverified_shape_layers=direct["unverified_shape_layer_count"],
            prior_complete=not missing and direct["unverified_shape_layer_count"]==0 and
                           direct["direct_calls"]>0 and direct["verified_calls"]==0,
            observed_projection_steps_per_rank=direct["measured_projection_steps_per_rank"],
            prior_owner=ctx.prior["owner"],prior_coverage=c.PRIOR)
    return NS(arm=arm,focus=rows,info=info)


def compare(a,b):
    left,right = a.arm,b.arm
    alignment = s.nat.align(left,right)
    http = alignment["http"]
    orders = [x.info["first_seen_worker"] for x in (a,b)]
    first = OBS.fc.first_diff(*orders)
    frames = OBS.fc.first_diff(left["layout"],right["layout"])
    check(len(FIELDS)==11 and all(set(alignment[k])==set(FIELDS)
          for k in ("warm_matches","measured_matches")), "missing event class")
    matched = [sum(u==v for u,v in zip(x["ids"],y["ids"]))
               for x,y in zip(left["rows"],right["rows"])]
    check(len(matched)==34 and matched[:2].count(512)==http["warm_exact"] and
          matched[2:].count(512)==http["measured_exact"], "output count drift")
    focus = t.compare(left,right,a.focus,b.focus)
    gates = dict(worker_order=first is None,layout=frames is None,
                 events=all(v==n for k,n in (("warm_matches",1024),("measured_matches",16384))
                            for v in alignment[k].values()),
                 output=sum(matched)==17408,prior_coverage=b.info["coverage"]["prior_complete"],
                 request20_sampled_state=all(x["count"]==0 for x in
                                     focus["observed_without_context_gate"].values()))
    return dict(first_worker_rank_difference=first,worker_order=pump.dispersion(orders),
                first_layout_step_difference=frames,events={k:alignment[k] for k in
                ("warm_matches","measured_matches")},matched_outputs=sum(matched),
                matched_warmup=sum(matched[:2]),matched_measured=sum(matched[2:]),
                warm_exact=http["warm_exact"],measured_exact=http["measured_exact"],
                first_output_differences={k:v["first_difference"] for k,v in
                                          http["differences"].items()},
                request20=focus,gates=gates)


def verdict(a,b=None):
    doc = dict(diagnostic_only=True,formal=False,numerical_gate_passed=False,
               full_state_credit=False,throughput_claim=False,free_admission=True,
               length=32768,simultaneous=True,bs=32,output=512,Aobs=a.info,
               Bobs=None,comparison=None,audit_exit=0)
    if b is not None:
        doc.update(Bobs=b.info,comparison=compare(a,b))
        doc["audit_exit"] = 0 if all(doc["comparison"]["gates"].values()) else 2
    return doc


def path(role,suffix):
    return HERE/f"free42-{role}.{suffix}"


def start(ctx,role,owner):
    check(owner.parent==ctx.scope and owner.name!=ctx.baseline and not owner.is_symlink()
          and re.fullmatch(r"[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+",owner.name), "owner identity")
    return encoded(dict(owner=owner.name,role=role,sources=ctx.sources42,env=ctx.env_sha))


def inventory(owner):
    closed(owner)
    files = []
    for item in sorted(owner.rglob("*")):
        check(not item.is_symlink(), "symlink in MAIN evidence")
        if item.is_file():
            name = item.relative_to(owner).as_posix()
            check("\n" not in name and "\\" not in name,"unsafe evidence file")
            files.append(f"{digest(item)}  ./{name}\n")
    check(files,"empty MAIN inventory")
    return "".join(files).encode()


def seal(role):
    proof = path(role,"seal")
    check(not proof.is_symlink(), "unsafe seal")
    doc = read(proof)
    for suffix in ("start","evidence","json"):
        item = path(role,suffix)
        check(not item.is_symlink() and digest(item)==doc[suffix],"changed "+suffix)
    return doc


def recover(ctx,role):
    seal(role)
    owner = ctx.scope/read(path(role,"start"))["owner"]
    check(path(role,"start").read_bytes()==start(ctx,role,owner), "different source or owner")
    check_list(owner,path(role,"evidence"),full=True)
    return owner


def finalize(helpers,ctx,role,owner=None):
    recheck = owner is None
    if recheck:
        owner = recover(ctx,role)
    else:
        check(path(role,"start").read_bytes()==start(ctx,role,owner), "unbound launch")
        once(path(role,"evidence"),inventory(owner))
        check_list(owner,path(role,"evidence"),full=True)
    current = observed(ctx,owner,role)
    control = None
    if role=="Bobs":
        ref = setup(helpers,"Aobs")
        check(ctx.prompts==ref.prompts and ctx.env_sha==ref.env_sha and
              ctx.rendered["tw_observe.py"]==ref.rendered["tw_observe.py"], "arm mismatch")
        native = observed(ref,recover(ref,"Aobs"),"Aobs")
        check(encoded(verdict(native))==path("Aobs","json").read_bytes(), "changed control")
        control = digest(path("Aobs","seal"))
        doc = verdict(native,current)
    else:
        doc = verdict(current)
    report = encoded(doc)
    receipt = dict(control=control, start=digest(path(role,"start")),
                   evidence=digest(path(role,"evidence")),json=sha(report))
    if recheck:
        check(encoded(receipt)==path(role,"seal").read_bytes()
              and report==path(role,"json").read_bytes(), "re-audit disagrees")
    else:
        once(path(role,"json"),report)
        once(path(role,"seal"),encoded(receipt))
    return dict(seal=digest(path(role,"seal")),report=doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit","recheck"))
    parser.add_argument("role",choices=("Aobs","Bobs"))
    parser.add_argument("--helpers",type=Path,required=True)
    parser.add_argument("--owner",type=Path)
    opt = parser.parse_args()
    role,action = opt.role,opt.action
    check(bool(opt.owner)==(action=="audit") and not opt.helpers.is_symlink()
          and not (opt.owner and opt.owner.is_symlink()),"owner only for audit")
    helpers = opt.helpers.resolve(strict=True)
    ctx = setup(helpers,role)
    if action=="plan":
        plan,_ = expected(ctx,Path("/plan")/role,role,1)
        result = dict(plan_only=True,role=role,plugins=plan["plugin_hashes"],
                      env=plan["plugin_env"],launcher=plan["launcher_sha"],
                      sources=ctx.sources42,ingress41=plan["ingress41"],
                      prior=ctx.prior,formal=False)
    elif action=="run":
        if role=="Bobs":
            seal("Aobs")  # Check the seal only. Do not parse the control's order.
        owner = ctx.h.owner_dir()
        with path(role,"start").open("xb") as f:
            f.write(start(ctx,role,owner))
        private(base.run,expected=expected)(ctx,role)
        return
    else:
        result = finalize(helpers,ctx,role,opt.owner.resolve(strict=True) if opt.owner else None)
    print(encoded(result).decode(),end="")
    if action=="audit" and result["report"]["audit_exit"]:
        raise SystemExit(2)


if __name__=="__main__":
    os.umask(0o077)
    main()
