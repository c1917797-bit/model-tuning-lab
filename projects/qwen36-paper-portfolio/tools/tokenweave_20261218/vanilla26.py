"""Ordered Q32 vanilla A3 with precisely the witness26 observer used on P.

In D/tw19wd: vanilla26.py {plan,run,audit} --helpers D/pressure02 --workspace W.
Add --owner A3 [--parent-owner CURRENT_P] at audit only. Independent MAIN owner.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import witness26 as w
import witness26_audit as review
from witness26 import KEY,POSITION,STEP,OBS,OWNERS,FC,base,check,digest,n,private,s

HERE=Path(__file__).resolve().parent
PINS={"witness26.py":"c0d24288a088a73e2277077330259d98a8101e7844874fef385e27034257643d",
      "witness26_audit.py":"e2772f1ea9811ce016a499746ef300e39e62daa48d321b90b657af8d370d440b"}
I=FC.KEYS.index(KEY)


def vanilla(p,a):
    # Reconstruct the native site first. Add exactly the same observation as P.
    raw=NS(**vars(p))
    raw.rendered={**p.rendered,"tw_observe.py":s.PINS["tw_observe.py"]}
    ctx=n.configure(raw,a)
    original=ctx.mp.stage.__globals__["HERE"]
    observer=w.render(ctx.prompt)
    class Site:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return NS(read_bytes=lambda:observer)
            return original/key
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))
    ctx.rendered["tw_observe.py"]=w.sha(observer)
    check(ctx.rendered=={k:p.rendered[k] for k in ("tw_wave.py","tw_observe.py","tw_capture.py")},
          "different native site")
    ctx.arm="A3"
    ctx.binding.update(arm=ctx.arm,prompt=ctx.prompt,steps=list(w.STEPS),reports=w.REPORTS,
                       witnesses={**PINS,**w.SOURCES},policy=w.score21.PINS)
    return ctx


def setup(helpers,workspace):
    for mod in (w,review):
        path=Path(mod.__file__).resolve()
        check(path.parent==HERE and digest(path)==PINS[path.name],"witness source drift")
    p,a=w.setup("P",helpers,workspace)
    return vanilla(p,a),a,p


expected=private(n.expected,__file__=__file__)
inspect=private(n.inspect,expected=expected)


def evidence(ctx,owner,arm):
    # The observer wrote the same files in the native Aobs directory.
    class NativeRoot:
        name=owner.name
        def __truediv__(self,key):
            check(key=="Bobs","unexpected witness root")
            return owner/"Aobs"
    check((owner/"Aobs").is_dir() and not (owner/"Bobs").exists(),"not native")
    return review.evidence(ctx,NativeRoot(),arm)


def choice(arm):
    """Report just the selected HTTP token digest, never an old logit."""
    ids=arm["rows"][I]["ids"]
    event=arm["events"][I][POSITION-1]
    return dict(owner=arm["summary"]["owner"],position=POSITION,
                first_486=OBS.token_hash(ids[:POSITION-1]),
                selected=OBS.token_hash(ids[POSITION-1:POSITION]),event=event._asdict())


def context(reference,arm,alignment,proof):
    """Separate, strictly local comparison. Does not grant replay credit."""
    http=alignment["http"]
    diff=http["differences"]
    single=(http["warm_exact"]==2 and http["measured_exact"]==31 and set(diff)=={KEY}
            and diff[KEY]["first_difference"]==POSITION)
    x,y=choice(reference),choice(arm)
    ex,ey=x["event"],y["event"]
    target=(ex==ey and ey["step"]==STEP and ey["role"]=="rejected" and
            ey["accepted"] is False and ey["draft"] is not None)
    tests=dict(geometry=proof["geometry_match"],scores=proof["processor_verified"],
               captured=proof["sampled_all"],prefix=all(alignment["at_827"].values()),
               http_prefix=x["first_486"]==y["first_486"],rejection=target,
               historical_relation=alignment["exact"] or single)
    return dict(checks=tests,eligible=all(tests.values()),only_487_request=single,
                same_selected=x["selected"]==y["selected"],strict=alignment["exact"])


def compare(a3,pnow,obs,pdoc,local_a,local_p):
    check(a3["summary"]["owner"]!=pnow["summary"]["owner"],"owner reuse")
    align=n.pair(a3,pnow)
    pobs=pdoc["evidence"]
    schedule=all(pdoc["gates"][k] for k in ("coverage","gdn_coverage","first_appearance"))
    by_step={x["event"]["step"]:x for x in pobs["frames"]}
    contrasts=[review.contrast(x,by_step[x["event"]["step"]]) for x in obs["frames"]
               if x["event"]["step"] in by_step]
    focus=next((x for x in contrasts if x["step"]==STEP),None)
    comparable=bool(local_a["eligible"] and local_p["eligible"] and schedule and
                    all(align["at_827"].values()) and focus and focus["same_event"]
                    and focus["same_position"])
    if not comparable:
        result="context_not_bound"
    elif focus["same_choice"]:
        result="same_observed_replacement"
    elif not focus["same_policy"]:
        result="different_processor_policy"
    elif focus["tied"]:
        result="tied_post_mask_maximum"
    elif not focus["same_raw_winner"] and all(
            f["focus"]["raw_max"] and not f["focus"]["raw_first_masked"] for f in (obs,pobs)):
        result="different_unmasked_raw_winners"
    else:
        result="different_post_mask_choices"
    return dict(alignment=align,comparisons=contrasts,focus=focus,prefix_comparable=comparable,
                post_827_is_followup_only=True,finding=result,causal_attribution=False)


def audit(ctx,a,p,owner,parent_owner,helpers):
    check(owner.name not in OWNERS.values() and owner!=parent_owner,"independent A3")
    refs=review.historical(helpers)
    a3=inspect(ctx,owner)
    obs=evidence(ctx,owner,a3)
    align=n.pair(a,a3)
    loc=context(a,a3,align,obs)
    appearance=a3["first"]==a3["dispatched"]==ctx.keys[2:]
    check(appearance,"native order")
    strict=align["exact"] and loc["eligible"] and appearance and obs["raw_max_all"]
    doc=dict(binding=ctx.binding,A1=a["summary"],A3=a3["summary"],A1_A3=align,evidence=obs,
             local_A3=loc,first_appearance=appearance,strict_A3=strict,
             http={k:choice(v) for k,v in (("A1",a),("P_prior",refs["P"]),
                                           ("B_prior",refs["B"]),("A3",a3))},
             historical_logits=False,formal=False,numerical_gate_passed=False,
             formal_performance=False,causal_attribution=False,free_admission=False,
             replay_exact=strict,source=digest(__file__))
    if parent_owner:
        parent,pnow=review.inspect(p,a,parent_owner,refs["P"])
        local_p=context(refs["P"],pnow,parent["reference"],parent["evidence"])
        pair=compare(a3,pnow,obs,parent,loc,local_p)
        doc["http"]["P_now"]=choice(pnow)
        doc.update(parent=parent,local_P=local_p,A3_P=pair,
                   replay_exact=strict and parent["replay_exact"] and pair["alignment"]["exact"])
    return doc


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    for name in ("helpers","workspace","owner","parent-owner"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),
                         required=name in ("helpers","workspace"))
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit") and (not opt.parent_owner or opt.owner),
          "owner arguments")
    ctx,a,p=setup(opt.helpers,opt.workspace)
    if opt.action=="run":
        private(base.run,expected=expected)(ctx,"Aobs")
        return
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        result=dict(arm="A3",role="Aobs",plan_only=True,formal=False,binding=ctx.binding,
                    plugins=plan["plugin_hashes"],env=plan["plugin_env"],launcher=plan["launcher_sha"])
    else:
        result=audit(ctx,a,p,opt.owner,opt.parent_owner,opt.helpers)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.action=="audit" and not result["replay_exact"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
