"""Trace one true MinTokens pass under the Q32 native-return observer."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import audit_observe as observed
import free21 as shadow
import free21_witness as witness
import sched21
import score21
from q64_audit import check, digest, read
from wave_entry import private

HERE=Path(__file__).resolve().parent
RAW="14cded8ec93dcb7608148cc85dfcb0039d9e6190f99fe32857ba0762865c8245"
OBSERVER="6d4d50b233c6d38c90a711e9faa8716e226156246c6e32e726dfabf55b0baccb"
SCORER="309fcd7129000f5b76eb591703d6a63b5b7706d5176a1223a920d5c6ca0aaf40"

AROUND='''        mask=None
        if rank==0:
            _install21()
            audit21=_Scores21(scores,counts,meta)
            token21=_scope21.set(audit21)
        try:
            out = old(self,logits,spec_decode_metadata)
        finally:
            if rank==0:
                _scope21.reset(token21)
'''


def render(observer):
    body=shadow.patch(observer,OBSERVER,[
        ("                del scores,top,ids","                del top,ids"),
        ("        out = old(self,logits,spec_decode_metadata)\n",AROUND),
        ("            try:\n                results = describe(",
         "            mask=audit21.finish(tokens)\n            del scores,audit21\n"
         "            try:\n                results = describe("),
        ("results=results,ranking=ranking)","results=results,ranking=ranking,mask=mask)"),
    ])
    body+=b"\n"+(HERE/"mask21_probe.py").read_bytes()
    compile(body,"<tw_observe.mask21>","exec")
    return body


class Sources(shadow.Sources):
    def __init__(self,folder):
        super().__init__(folder)
        self.files["tw_observe.py"]=render(self.files["tw_observe.py"])
        self.rendered["tw_observe.py"]=shadow.sha(self.files["tw_observe.py"])


def setup(helpers,workspace):
    check(digest(shadow.__file__)==RAW and digest(score21.__file__)==SCORER,"diagnostic source drift")
    configure=private(shadow.configure,Sources=Sources)
    ctx,a=private(shadow.setup,configure=configure)(helpers)
    proof=shadow.alt.verify(ctx,ctx.scope/witness.ALT_OWNER,helpers,None)
    check(proof["receipt_sha256"]==witness.ALT_RECEIPT and proof["report_sha256"]==witness.ALT_REPORT,
          "historical ALT verify binding")
    ctx.proof=proof
    model,=[Path(s) for s in ctx.original if isinstance(s,str) and s.endswith("/model")]
    for name,pin in score21.PINS.items():
        check(digest((model if name=="generation_config.json" else workspace)/name)==pin,name)
    ids=read(model/"generation_config.json")["eos_token_id"]
    ctx.stops={observed.token_hash([i]) for i in ids}
    return ctx,a


def expected(ctx,root,role,port):
    plan,files=private(shadow.expected,__file__=__file__)(ctx,root,role,port)
    plan.update(native_policy=score21.PINS,prior_alt_verify=ctx.proof,raw_observer=OBSERVER,
                mask_observer=digest(HERE/"mask21_probe.py"))
    return plan,files


run=private(shadow.base.run,expected=expected)
audit_raw=private(shadow.audit,expected=expected)


def valid_hash(value):
    return isinstance(value,str) and len(value)==64 and len(bytes.fromhex(value))==32


def finite(*values):
    return all(type(x) in (float,int) and math.isfinite(x) for x in values)


def inspect_frame(frame,stops):
    obs=frame["mask"]
    counts=[r[3] for r in frame["rows"]]
    pos=0
    targets=[]
    bonus=[]
    for n in counts:
        check(n in (0,1),"not MTP1")
        if n:
            targets.append(pos)
        pos+=n
        bonus.append(pos)
        pos+=1
    check(obs["targets"]==targets and obs["bonus"]==bonus and len(frame["ranking"])==pos
          and obs["calls"] in ((1,) if targets else (0,1))
          and len(obs["masks"])==len(targets) and
          len(obs["picks"])==len(frame["results"])==len(counts),"native mask coverage")
    masks={}
    for i,(slot,m) in enumerate(zip((s for s,n in enumerate(counts) if n),obs["masks"])):
        check(m["slot"]==slot and m["index"]==targets[i] and m["raw_equal"] is True
              and m["only_mask"] is True,"target binding or unrelated changes")
        expected=set(m["stops"])
        changed=set(m["changes"])
        check(len(m["stops"])==len(expected) and len(changed)==len(m["changes"]) and
              all(valid_hash(t) for t in expected) and m["minimum"]==512 and
              type(m["prior"]) is int and 0<=m["prior"]<=512 and expected and
              changed==(expected if m["prior"]<512 else set()),"observed vs actual mask")
        before,v0,c0=m["before"]
        after,v1,c1=m["after"]
        check(valid_hash(before) and valid_hash(after) and finite(v0,c0,v1,c1) and
              v0>=v1>=c1 and c0==c1 and after not in changed and
              (before in changed or before==after),"invalid changed winner or score")
        masks[slot]=m
    for slot,(out,result) in enumerate(zip(obs["picks"],frame["results"])):
        check(len(out)==result[0] and out[0][1]==result[2],"sampler return binding")
        for j,(index,choice,score,maximum,best) in enumerate(out):
            target=counts[slot] and not j
            check(index==(masks[slot]["index"] if target else bonus[slot]) and
                  valid_hash(choice) and valid_hash(best) and finite(score,maximum) and score<=maximum,
                  "selected raw row or score")
            first,second,margin=frame["ranking"][index]
            check(finite(margin) and margin>=0 and (margin==0 or first==best) and
                  (choice!=first or score==maximum) and
                  (choice!=second or maximum-score==margin),"raw score vs original top two")
            if target:
                m=masks[slot]
                check(m["before"]==[best,maximum,score] and choice not in m["changes"],
                      "actual raw vs pre-processor score")
    return masks


def observations(bound,frames,doc,stops):
    per_frame=[inspect_frame(f,stops) for f in frames]
    totals=Counter()
    slots=[m for table in per_frame for m in table.values()]
    check(slots,"no observed native min-token action")
    totals.update(processor_calls=sum(f["mask"]["calls"] for f in frames),
                  target_rows=len(slots),changed_target_rows=sum(bool(m["changes"]) for m in slots),
                  masked_columns=sum(len(m["changes"]) for m in slots),
                  changed_winners=sum(m["before"][0]!=m["after"][0] for m in slots))
    exceptions=[]
    for key,case,events in zip(observed.fc.KEYS,bound["rows"],bound["events"]):
        check(len(events)==len(case["ids"])==512,"incomplete HTTP stream")
        cut=doc["comparison"]["differences"].get(key,{}).get("first_difference")
        for j,ev in enumerate(events):
            f=frames[ev.step-1]
            pick=f["mask"]["picks"][ev.slot][int(ev.role=="bonus")]
            index,choice,value,maximum,best=pick
            check(choice==observed.token_hash(case["ids"][j:j+1]),"choice vs HTTP")
            totals["matched_return_scores"]+=1
            first,second,margin=f["ranking"][index]
            raw_ok=choice==first or (choice==second and margin==0)
            spec=ev.role in ("accepted","rejected")
            policy_ok=False
            row=None
            if spec:
                row=per_frame[ev.step-1][ev.slot]
                totals["emitted_target_rows"]+=1
                policy_ok=row["after"][2]==row["after"][1]
                totals["post_mask_target_is_max"]+=int(policy_ok)
                totals["prior_matches_HTTP"]+=int(row["prior"]==j)
            if raw_ok and (not spec or policy_ok):
                continue
            observed_mask=bool(spec and policy_ok and row["prior"]==j and best in stops and
                               best in row["changes"] and best!=row["after"][0] and value<maximum)
            totals["raw_exceptions"]+=int(not raw_ok)
            totals["mask_observed_on_exception"]+=int(observed_mask)
            totals["unresolved"]+=int(not observed_mask)
            exceptions.append(dict(key=key,output=j+1,step=ev.step,role=ev.role,
                   first_mismatch=cut==j+1,original_raw_pass=raw_ok,
                   raw_gap=maximum-value,raw_winner_is_configured_eos=best in stops,
                   raw_winner_masked=bool(row and best in row["changes"]),
                   selected_second=choice==second,
                   selected_meets_post_max=policy_ok if spec else None,
                   observed_spec_min_tokens=observed_mask))
    check(totals["matched_return_scores"]==34*512 and totals["emitted_target_rows"]==len(slots)
          and totals["raw_exceptions"]==doc["scores"]["pre_sample_token_rank"].get("other",0),
          "HTTP, native target, or raw exception count")
    return dict(counts=totals,exceptions=exceptions,
                actual_spec_target_before_after=True,bonus_processor_observed=False,
                post_target_selection_matches=totals["post_mask_target_is_max"]==len(slots),
                scope="Only the actual MTP target min-token method is observed. "
                      "Bonus and ordinary choices have raw scores only. "
                      "Observed masking does not establish the cause of cross-run drift.")


def audit(ctx,a,owner):
    doc=audit_raw(ctx,a,owner)
    b=sched21.bind_shadow(ctx,owner,doc)
    root=owner/"Bobs"
    for key in observed.fc.KEYS:
        req=read(root/"client"/key/"request.json")
        check(req["temperature"]==0 and req["min_tokens"]==req["max_tokens"]==512 and
              req["ignore_eos"] is True,"request policy")
    path=root/"q38_observe"/"sample-0.jsonl"
    blob=path.read_bytes()
    check(shadow.sha(blob)==doc["Bobs"]["trace_sha256"][path.name],"sampler evidence drift")
    frames=[json.loads(line) for line in blob.splitlines()[1:]]
    doc["native_min_tokens"]=observations(b,frames,doc,ctx.stops)
    return doc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("--helpers",type=Path,required=True)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--owner",type=Path)
    args=parser.parse_args()
    check(bool(args.owner)==(args.action=="audit"),"audit requires --owner")
    ctx,a=setup(args.helpers.resolve(strict=True),args.workspace.resolve(strict=True))
    if args.action=="run":
        run(ctx,"Bobs")
        return
    if args.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        check(shadow.base.q64.sha_env(ctx.env)==ctx.env_sha,"base environment")
        doc=dict(plan_only=True,authorized_run=False,launcher_sha=plan["launcher_sha"],
                 pins=plan["plugin_hashes"],observer=plan["mask_observer"],
                 native_policy=plan["native_policy"],prior_alt_verify=ctx.proof)
    else:
        doc=audit(ctx,a,args.owner.resolve(strict=True))
    print(json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False))
    if args.action=="audit" and (not doc["raw_sampler_coverage_passed"] or
                                 not doc["native_min_tokens"]["post_target_selection_matches"]):
        raise SystemExit(2)


if __name__=="__main__":
    main()
