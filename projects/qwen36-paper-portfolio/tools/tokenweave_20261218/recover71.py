"""Read the rejected S71 run with explicit per-arm observer identities.

No change to the original state reader or its verdict. Neither launch nor
acceptance is possible here. Report the first sampler divergence separately
from the critical path and the original source equality requirement.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import entry71 as e
from entry71 import check, digest, parent, render71

PINS = ("900d9817de335d63bba32b859fe06d3dc7cff8a8870db1f6e698214b6d11a1bb",
        "23d3dc90fb3069da96c82cba19f43e8c2cc884e281bf08cf52fd49ca0573a59c")
OWNER = "tw71-c64.iDbdnObf"
STAGE = "tw71-cycles.6JbWRMQw"


def sources(a,b):
    ext=render71.suffix()
    check(len(ext)==9222 and len(a)==25752 and
          (render71.sha(a),render71.sha(b))==PINS and
          render71._extend(a,ext)==b, "observer pair")


def compare(left,right):
    a,b = left["arm"],right["arm"]
    x,y = left["summary"],right["summary"]
    check((x["source"],y["source"])==PINS and x["owner"]==e.NATIVE and y["owner"]==OWNER
          and a["release"]!=b["release"] and a["pid"]!=b["pid"]
          and a["summary"]["sse_set_sha256"]!=b["summary"]["sse_set_sha256"]
          and all(x[k]==y[k] for k in ("logits_dtype","vocab","committed"))
          and len(a["rows"])==len(b["rows"])==34
          and all((l["request"],l["cached"])==(r["request"],r["cached"])
                  for l,r in zip(a["rows"],b["rows"])), "independence, ABI or inputs")
    state=parent.state38
    try:
        state.compare(left,right)
    except ValueError as exc:
        check(str(exc)=="independence, ABI or inputs", "unexpected original result")
    else:
        raise ValueError("S71 rejection not reproduced")
    ad,ao=state._decisions(a)
    bd,bo=state._decisions(b)
    layout=state._first(a["layout"],b["layout"])
    drafts=state._first(ad,bd)
    events=state._first(ao,bo)
    end=min([len(ao),len(bo)]+[k-1 for k in (layout,drafts) if k]+([events] if events else []))
    differences,matched,first={},{},None
    n=0
    for i,name in enumerate(state.KEYS):
        u,v=a["events"][i],b["events"][i]
        l,r=left["committed"][name],right["committed"][name]
        check(len(u)==len(v)==len(l)==len(r)==512,"sampler length")
        for p,(x,y) in enumerate(zip(u,v)):
            same=(x.step==y.step<=end and x.slot==y.slot and x.offset==y.offset and x.draft==y.draft)
            n+=int(same)
            changed=dict(hidden=l[p][0]!=r[p][0],logits=l[p][1]!=r[p][1],
                unused_bonus=left["extras"][name].get(p+1)!=right["extras"][name].get(p+1),
                ids=a["rows"][i]["ids"][p]!=b["rows"][i]["ids"][p],events=x!=y)
            fields=[k for k in changed if changed[k]]
            for k in fields:
                differences[k]=differences.get(k,0)+1
                if same:
                    matched[k]=matched.get(k,0)+1
            step=min(x.step,y.step)
            if fields and (first is None or step<first["step"]):
                first=dict(step=step,position=p+1,request=name,fields=fields,matched_batch_inputs=same)
    if layout and (first is None or layout<first["step"]):
        first=dict(step=layout,fields=["layout"],matched_batch_inputs=False)
    return dict(first_difference=first,matched_through_step=end,comparable_committed=n,
        differing_positions=differences,changed_on_common_prefix=matched,
        layout_first=layout,drafts_first=drafts,output_or_event_first=events,
        committed_exact=not any(k in differences for k in ("hidden","logits")),
        ordered_exact=not differences and not layout and not drafts and not events,
        observer_sources=PINS,observer_source_equal=False,original_rejection_reproduced=True,
        formal=False,full_model_state=False,causal_attribution=False)


def run(d):
    stage,owner=e.HERE,d.parent/OWNER
    check(stage==d/STAGE and digest(stage/"launch.sha256")=="52c0ef26448b1b2fc3dc08e0f1809765f25d063547f42ebb7dee67377b972723"
          and digest(stage/"Bobs.evidence")=="3559daee1e3de204cd7c679fff2ee9d2de2fa2da47035fa5fc20dd86766220e2"
          and digest(owner/"SHA256SUMS")=="a081d4295d64b7d4917b134659d674368a61bd06b9ba4db5ae1497af594dd6e9"
          and (stage/"relay71/exit").read_bytes()==(stage/"Bobs.exit").read_bytes()==b"1\n"
          and (stage/"Bobs.json").read_bytes()==b"", "original failure")
    work=d/"tw38-oracle.PYEzbwtI"
    a,b,receipts,plan=e.contexts(work)
    check(e.encoded(plan)==(stage/"plan.json").read_bytes(),"plan mismatch")
    sources((d.parent/e.NATIVE/"Aobs/site/tw_observe.py").read_bytes(),
            (owner/"Bobs/site/tw_observe.py").read_bytes())
    # Only the state comparison differs. Reopen both arms, full input ABI,
    # worker trace, independent resident evidence and both cycle readers.
    proxy=SimpleNamespace(**dict(vars(parent),state38=SimpleNamespace(compare=compare)))
    result=e.private(e.audit,parent=proxy)(work,a,b,receipts,owner)
    result["gates"]["same_observer_source"]=False
    result.update(diagnosis_exit=2,original_exit=1,recovery_only=True,full_state_credit=False)
    return result


if __name__=="__main__":
    check(len(sys.argv)==2,"evidence path")
    sys.stdout.buffer.write(e.encoded(run(Path(sys.argv[1]).resolve(strict=True))))
