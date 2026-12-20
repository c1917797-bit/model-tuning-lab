"""Audit free A vs free B vs native R replaying B's first-admission order.

Run in tw19wd. Reads the three original TP4 owners and both audit reports.
No accelerator, replay generation, HTTP requests, model tensors or prompt export.
Success means the diagnostic was produced, never that the free pair passed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import replay23 as replay
import tree_path23 as trees
from replay23 import p, check, digest, KEYS, ANCHORS

REPLAY="96c7f1d2470f083e2e9847d36579a94acba991b2206b6f3ab4aebca7dcf35a0b"
TREE="fdbee9abd033fa542a1cf2ce620d769488441c86d9854abea1248fb2643f1261"
PLACE=("step","slot","row","start","q","total")
COHORTS=("warm","first","later","exact")


def row(a,b,r,classes):
    """Distinguish same logical placement from physical TW shard coordinates."""
    x,y,z=(v["loc"] for v in (a,b,r))
    check(not x["split"] and not z["split"],"native split")
    ab,rb,ar=p.contrast(a,b),p.contrast(r,b),p.contrast(a,r)
    def place(loc):
        return tuple(loc[k] for k in PLACE)
    def tree(loc):
        return trees.signature(loc,classes)
    ta,tb,tr=map(tree,(x,y,z))
    original=tree(dict(y,local=y["row"],length=y["total"])) if y["split"] else tb
    paired=place(y)==place(z)
    changed=place(x)!=place(z)
    # A and R are unmodified native paths. A different post-AR digest alone
    # cannot support a placement hypothesis when any local operand differs.
    if not paired:
        finding="replay_placement_differs"
    elif rb["first_observed"]!="equal":
        finding="same_placement_replay_"+rb["first_observed"]
    elif tb!=original or tb!=tr:
        finding="replay_signature_differs"
    elif ab["first_observed"]!="all_reduce":
        finding="free_"+ab["first_observed"]
    elif not changed:
        finding="native_same_placement_ar_differs"
    elif ta==tr:
        finding="native_same_tree_ar_differs"
    else:
        finding="native_placement_witness"
    return dict(finding=finding,free=ab["first_observed"],replay=rb["first_observed"],
                native=ar["first_observed"],split=y["split"],split_preserves_tree=tb==original,
                free_same_placement=place(x)==place(y),replay_same_placement=paired,
                free_same_tree=ta==tb,replay_same_tree=tb==tr,native_same_tree=ta==tr,
                native_same_width=x["length"]==z["length"],native_same_row=x["row"]==z["row"])


def grid(arms):
    """Full Q64 grid only. Zero hits are observed, never inferred from missing rows."""
    check(len(arms)==3 and len(KEYS)==34 and len(ANCHORS)==12,"scope")
    owners=[s[0]["summary"]["owner"] for s in arms]
    check(len(set(owners))==3,"owner reuse")
    for field in ("release","pid"):
        check(len({json.dumps(s[0][field],sort_keys=True) for s in arms})==3,"run independence")
    check(len({s[0]["summary"]["sse_set_sha256"] for s in arms})==3,"HTTP independence")
    expected={(k,pos) for k in KEYS for pos in ANCHORS}
    cached=[]
    for arm,first,rows in arms:
        check(len(arm["rows"])==len(arm["events"])==34 and set(first["records"])==set(KEYS),
              "request coverage")
        observed=[d["cached"] for d in arm["rows"]]
        check(all((type(n) is int and n==0) or (i<2 and n is None)
                  for i,n in enumerate(observed)),"Q64 APC changed or missing")
        cached.append(observed)
        check(set(rows)==expected,"anchor coverage")
        for i,k in enumerate(KEYS):
            check(len(arm["rows"][i]["ids"])==len(arm["events"][i])==512 and
                  first["records"][k]["history"][0][0]==0,"prefill origin or output coverage")
            check(arm["rows"][i]["request"]==arms[0][0]["rows"][i]["request"] and
                  first["records"][k]["prompt"]==arms[0][1]["records"][k]["prompt"],
                  "request identity")
    check(cached[0]==cached[1]==cached[2],"APC metadata differs")
    return owners,cached


def summarize(arms,classes,matched):
    owners,cached=grid(arms)
    counts={c:Counter() for c in COHORTS}
    requests={}
    for i,k in enumerate(KEYS):
        a,b,r=(s[0]["rows"][i]["ids"] for s in arms)
        diff=p.free.obs.fc.first_diff
        d,dr,dn=diff(a,b),diff(r,b),diff(a,r)
        cohort="warm" if i<2 else "exact" if d is None else "first" if d==1 else "later"
        first=[s[1]["records"][k] for s in arms]
        def same(j,field):
            return first[j][field]==first[1][field]
        check((d!=1)==same(0,"choice") and (dr!=1)==same(2,"choice"),"first choice vs SSE")
        evidence=[row(*(s[2][k,pos] for s in arms),classes) for pos in ANCHORS]
        c=counts[cohort]
        c["requests"]+=1
        c["anchors"]+=len(evidence)
        c.update(v["finding"] for v in evidence)
        for flag in ("free_same_placement","replay_same_placement","free_same_tree",
                     "replay_same_tree","native_same_width","native_same_row","split"):
            c[flag]+=sum(v[flag] for v in evidence)
        c["split_changes_tree"]+=sum(v["split"] and not v["split_preserves_tree"] for v in evidence)
        local=[pos for pos,v in zip(ANCHORS,evidence) if v["finding"]=="native_placement_witness"]
        c["requests_with_witness"]+=int(bool(local))
        c["replay_output_exact"]+=int(dr is None)
        c["native_output_exact"]+=int(dn is None)
        item=dict(cohort=cohort,free_first_diff=d,replay_first_diff=dr,native_first_diff=dn,
                  free_same_hidden=same(0,"hidden"),free_same_logits=same(0,"logits"),
                  replay_same_hidden=same(2,"hidden"),replay_same_logits=same(2,"logits"),
                  replay_same_prefill_history=same(2,"history"),free_same_prefill_history=same(0,"history"),
                  placement_witness_positions=local,anchors=evidence)
        if d is None:
            status="no_free_token_difference"
        elif not matched or dr is not None:
            status="first_replay_unresolved" if d==1 else "later_replay_unresolved"
        elif d>1:
            status="later_decode_not_observed"
        elif same(0,"logits"):
            status="first_equal_logits_unresolved"
        else:
            status="first_prefill_witness_only" if local else "first_no_placement_witness"
        item["token_scope"]=status
        c[status]+=1
        if d is not None:
            events=[s[0]["events"][i][d-1] for s in arms]
            item["at_free_difference"]=dict(roles=[e.role for e in events],
                same_draft=events[0].draft==events[1].draft,
                same_acceptance=events[0].accepted==events[1].accepted,
                same_slot=events[0].slot==events[1].slot,prior_prefix_matches_replay=dr is None or dr>=d)
        requests[k]=item
    return dict(owners=owners,counts=counts,requests=requests,
                warm_apc=[v[:2] for v in cached],measured_apc_total=[sum(v[2:]) for v in cached],
                anchors_zero_based=list(ANCHORS),token_positions_one_based=True,
                arms=["free_native","free_candidate","ordered_native_replay"],
                layer=0,sparse_prefill_only=True,tree_model="conditional_tp4_k64",
                causal_attribution=False,numerical_gate_passed=False,formal_performance=False)


def bind(path,expected):
    # Serialize through the original audit's exact JSON encoding, including
    # integer counter keys, and reject even extra or silently overwritten fields.
    raw=path.read_bytes()
    check(raw==(json.dumps(expected,sort_keys=True,allow_nan=False)+"\n").encode(),
          "audit receipt drift")
    return p.sha(raw)


def audit(opt):
    check(digest(p.__file__)==trees.PROBE==replay.PROBE and digest(replay.__file__)==REPLAY
          and digest(trees.__file__)==TREE,"source drift")
    classes=trees.load_trees(opt.helpers.parent/"tw22route")
    ctx=p.setup(opt.helpers,opt.frozen)
    a=p.inspect(ctx,opt.control,"Aobs")
    native,b=replay.prepare(ctx,opt.candidate)
    r=replay.inspect(native,opt.replay)
    free_report=dict(free_admission=True,causal_attribution=False,formal_performance=False,
                     numerical_gate_passed=False,anchors=list(ANCHORS),layer=0,
                     observer_sha256=p.OBSERVER,prior=ctx.prior,Aobs=a[0]["summary"],
                     Bobs=b[0]["summary"],**p.compare(a,b))
    free_pin=bind(opt.report,free_report)
    # compare calls inspect before alignment. Use the already reopened replay
    # so both the triangle and the regenerated report consume identical data.
    compare=replay.private(replay.compare,inspect=lambda context,owner:r)
    exact=compare(native,b,opt.replay)
    replay_report=dict(binding=native.binding,length=65536,prior=native.prior,
                       role_order=["Aobs","Bobs"],free_pair=False,ordered_api_only=True,
                       formal=False,formal_performance=False,causal_attribution=False,
                       numerical_gate_passed=False,**exact)
    replay_pin=bind(opt.replay_report,replay_report)
    out=summarize((a,b,r),classes,exact["replay_exact"])
    out.update(free_audit=free_pin,replay_audit=replay_pin,replay_exact=exact["replay_exact"],
               replay_gates=exact["gates"],tree_training=trees.TRAIN,tree_holdout=trees.HOLD,
               source_file=digest(__file__))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("helpers","frozen","control","candidate","replay","report","replay-report"):
        parser.add_argument("--"+name,required=True,type=lambda v:Path(v).resolve(strict=True))
    print(json.dumps(audit(parser.parse_args()),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
