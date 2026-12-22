"""Independent S38 free / ordered Q64 diagnostics. No performance credit.

Run from a fresh helper directory with D/tw19wd on sys.path. Stage A
collects the full native sampler trace once. B uses the new verify proof
and no order controls. R replays only the order of B prompt admission
through the native model. audit always compares newly sealed observations.
"""
import argparse
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace as NS

import q64native27 as native
from q64native27 import z,check,digest,p,private,sha,base
import proof38
import state38

STACK = NS(STACK=proof38.MANIFEST, SITE=proof38.SITE,
           deployment=private(z.s.deployment,SITE=proof38.SITE,STACK=proof38.MANIFEST))
spec = private(p.spec, stack=STACK)
expected = private(p.expected, spec=spec, __file__=__file__)
frozen_inputs = "natural-q64.QArrOr70/private/frozen.json"
HERE = Path(__file__).resolve().parent
PINS = {**z.s.PINS,**z.PINS,**native.SOURCES,
        "q64native27.py":"5455f41f59aa9386c2bbcb2d380f4852e21aff9173274a713ea43d73d9cdc52d"}


def render(source,prompt):
    return state38.render(z.render(source,prompt))


def bind(ctx,root,site,report,pin):
    """Independently reopen verification even if natural request orders differ.

    This is admission for state diagnostics only. A free HTTP difference
    remains a failure and is never turned into performance permission.
    """
    check(re.fullmatch(r"[a-f0-9]{64}",pin) and digest(report)==pin,"proof pin")
    doc=json.loads(p.blob(report))
    check(re.fullmatch(r"tw38-lv[a-z0-9-]*\.[a-zA-Z0-9_-]+",doc["owner"]),"verify identity")
    owner=ctx.scope/doc["owner"]
    check(not owner.is_symlink() and (owner/"exit_code").read_text().strip()=="0",
          "incomplete verify owner")
    tag=doc["owner"].split(".")[0]
    http=site/(tag+".json")
    with tempfile.TemporaryDirectory() as tmp:
        result=proof38.verify(root/"tw26c64",site,owner,http,site,Path(tmp))
        check(z.q.encoded(result)==p.blob(report),"independent proof mismatch")
        coverage=json.loads((Path(tmp)/"coverage.json").read_bytes())
    summary=json.loads(p.blob(http))
    check(doc["http_exit"]==int(p.blob(site/(tag+"-http-exit"))) and
          summary["exact_streams"]==doc["exact_streams"] and
          summary["A"]==json.loads(p.blob(site/(tag+"-plan.json")))["native"] and
          summary["plugin_hashes"]==proof38.SITE,"verification provenance")
    policy=z.q.old.g.policy(owner)
    check(policy==z.q.m.guard.ALLOWED and len(policy)==25,"guard policy")
    worker=lambda data,rank,mode,pid:z.q.old.g.check_worker(data,rank,mode,pid,policy)
    receipts=private(z.s.receipts,SITE=proof38.SITE,
                     stack=NS(base=z.s.stack.base,check_worker=worker))
    stats,_,calls,pairs=receipts(owner/"candidate"/"q38_weave","verify")
    selected=sorted({x["n"] for x in calls})
    projected=coverage["projection"]
    n=len(calls)
    check(all(coverage[k]==v for k,v in stats.items() if k!="unique_shape_layers")
          and stats["verified_calls"]==stats["direct_calls"]==doc["verified_calls"]>0
          and selected==projected["selected_rows"] and n==projected["eligible_steps"]==doc["eligible_steps"]>0
          and doc["actual_input_checks"]==doc["boundary_checks"]==4*189*n
          and doc["expected_nd_restores_from_verified_steps"]==4*173*n
          and projected["true_same_input_check"] and projected["pins"]==proof38.SITE,
          "incomplete mixed checks")
    ctx.prior=dict(owner=owner.name,proof_sha256=pin,selected_rows=selected,
                   verified_shape_layers=len(pairs),verified_direct=stats["verified_calls"],
                   verification_only=True,verify_evidence=summary["manifest_sha256"],
                   verify_exact_streams=summary["exact_streams"],verify_measured_exact=summary["measured_exact"],
                   verify_steps=n,guard_layout_sha256=coverage["guard_layout_sha256"],
                   numerical_credit_for_fallback=False)
    ctx.covered=pairs
    return receipts


def setup(work,report=None,pin=None):
    site=work/"site"
    root=work.parent
    h=root/"pressure02"
    check(z.HERE==root/"tw19wd" and z.q.PAPER==root/"tw22paper" and
          proof38.c is z.q.m and all(digest(z.HERE/k)==v for k,v in PINS.items()),
          "frozen observer sources")
    proof38.deployment(root/"tw26c64",site)
    ctx=base.setup(h,z.LENGTH,root/frozen_inputs)
    check(len(ctx.prompts)==34 and all(len(r)==65536 for r in ctx.prompts)
          and base.q64.sha_env(ctx.env)==ctx.env_sha,"input or environment")
    ctx.prompt=z.OBS.token_hash(ctx.prompts[z.I])
    observer=render(p.blob(z.HERE/"tw_observe.py"),ctx.prompt)
    private(p.stage,render=lambda source:observer,OBSERVER=sha(observer),stack=STACK)(ctx,site)
    receipts=None if report is None else bind(ctx,root,site,report,pin)
    return ctx,receipts


def observe(ctx,owner,role,receipts):
    check(role in ("Aobs","Bobs") and (role=="Aobs" or receipts is not None),"verify required")
    read=private(z.inspect,render=render,STACK=STACK,expected=expected)
    result=read(ctx,owner,role,receipts)
    arm=result[0][0]
    if role=="Bobs":
        ids=arm["summary"]["vtc22"]["pids"]
        arm["summary"]["resident"]=proof38.resident(owner,ids,role="Bobs",mode="measure")
    else:
        check(not (owner/role/"q38_resident38").exists(),"packed control")
    return result


def view(ctx,owner,candidate,receipts):
    mod=NS(**dict(vars(z),render=render,STACK=STACK,
                  inspect=lambda *args: candidate))
    # Keep the original three-way source pins and worker-order recovery.
    ordered,seen=private(native.prepare,z=mod)(ctx,owner,receipts)
    check(seen is candidate,"candidate binding")
    order_expected=private(native.expected,z=mod,__file__=__file__)
    inspector=private(native.inspect,z=mod,expected=order_expected)
    return ordered,order_expected,inspector


def summarize(arm,state):
    return dict(observed=arm[0][0]["summary"],sampler=state["summary"])


def joined(left,right):
    alignment=native.legacy.nat.align(left[0][0],right[0][0])
    head=p.compare(left[0],right[0])
    check(head.pop("full")==alignment["http"],"HTTP and sampler disagree")
    return dict(alignment=alignment,**head)


def verdict(alignment,state,covered):
    http=alignment["http"]
    return dict(outputs=bool(http["warm_exact"]==2 and http["measured_exact"]==32),
                committed_state=state["committed_exact"] is True,
                coverage=bool(covered),all_sampler_rows=state["ordered_exact"] is True)


def cli():
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("action",choices=("plan","run","audit"))
    par.add_argument("case",choices=("A","B","R"))
    par.add_argument("--work",type=Path,required=True)
    for name in ("owner","control","candidate","proof","repeat"):
        par.add_argument("--"+name,type=Path)
    par.add_argument("--pin")
    a=par.parse_args()
    action,case=a.action,a.case
    audit=action=="audit"
    check(audit==bool(a.owner) and bool(a.candidate)==(case=="R")
          and bool(a.control)==(audit and case=="B")
          and (not a.repeat or (audit and case=="R"))
          and bool(a.proof)==bool(a.pin)==(case!="A"),"wrong proof, role or owner")
    work=a.work.resolve(strict=True)
    check(not any(d.is_symlink() for d in (a.work,a.owner,a.control,a.candidate,a.repeat,a.proof)
                  if d is not None),"symlink")
    ctx,receipts=setup(work,a.proof,a.pin)
    def target(path):
        dest=path.resolve(strict=True)
        check(dest.parent==ctx.scope and dest.name!=ctx.baseline,"owner scope")
        return dest
    role="Bobs" if case=="B" else "Aobs"
    context,launcher=ctx,expected
    if case=="R":
        b=target(a.candidate)
        candidate=observe(ctx,b,"Bobs",receipts)
        check(native.covered(candidate),"unknown direct writes or unchecked projection height")
        bstate=state38.audit(b/"Bobs",candidate[0][0])
        context,launcher,reader=view(ctx,b,candidate,receipts)
    if action=="run":
        private(base.run,expected=launcher)(context,role)
        return
    out=dict(arm=case,free_admission=case!="R",ordered_api_only=case=="R",
             prior=ctx.prior,length=65536,output=512,simultaneous=True,bs=32,
             formal=False,formal_performance=False,numerical_gate_passed=False,
             full_state_credit=False,diagnostic_only=True,throughput_claim=False,
             observer=ctx.rendered["tw_observe.py"],launcher=digest(__file__))
    status=0
    if not audit:
        plan,_=launcher(context,Path("/plan")/role,role,1)
        check(base.q64.sha_env(ctx.env)==ctx.env_sha and plan["launcher_sha"]==digest(__file__),
              "launcher identity")
        out.update(plan_only=True,plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                   binding=getattr(context,"binding",None))
    else:
        owner=target(a.owner)
        live=reader(context,owner) if case=="R" else observe(ctx,owner,role,receipts)
        state=state38.audit(owner/role,live[0][0])
        out.update(owner=owner.name,**summarize(live,state))
        if case=="B":
            control=target(a.control)
            ref=observe(ctx,control,"Aobs",None)
            left=state38.audit(control/"Aobs",ref[0][0])
            out.update(control=control.name,**joined(ref,live))
            compare=state38.compare(left,state)
            gates=verdict(out["alignment"],compare,native.covered(live))
            # Batch placement is an independent diagnostic under free admission.
            out.update(state=compare,gates=gates)
        elif case=="R":
            compare=state38.compare(state,bstate)
            result=native.compare(context,candidate,live)
            gates=dict(result["gates"],**verdict(result["alignment"],compare,
                                               native.covered(candidate)))
            result["gates"]=gates
            result["replay_exact"]=all(gates.values())
            out.update(source=b.name,binding=context.binding,state=compare,**result)
            if a.repeat:
                previous=target(a.repeat)
                other=reader(context,previous)
                other_state=state38.audit(previous/"Aobs",other[0][0])
                comparison=state38.compare(other_state,state)
                out.update(repeated_native=previous.name,native_repeat=comparison)
                gates["native_repeat"]=comparison["ordered_exact"]
                out["replay_exact"]=all(gates.values())
        if case!="A":
            status=0 if all(out["gates"].values()) else 2
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if status:
        raise SystemExit(status)


if __name__=="__main__":
    cli()
