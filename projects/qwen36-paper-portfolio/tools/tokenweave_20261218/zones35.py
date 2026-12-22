"""Cross-check Q64 free-placement observations without exporting private data.

Only first-layer probes are observed. Nothing here qualifies tokens or states.
The split-vs-unsplit signature uses a no-padding hypothesis, never a native run.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import cycle35 as c
from cycle35 import p,z,check

PROBE="0e56fd106358106348c2d27ba6daaf2d671ed38dc06d5a339001484b7a32edfd"


def classify(a,b,keys,diff,anchors):
    check(len(keys)==len(set(keys))==32 and len(anchors)==len(set(anchors))==12
          and 0 in anchors and set(diff)<=set(keys),"coverage")
    counts,rows,zero,flat,position,link=(Counter() for _ in range(6))
    focus={}
    for key in keys:
        for i in anchors:
            x,y=a[key,i],b[key,i]
            v=p.contrast(x,y)
            ax,bx=v["conditional_k64"]
            before,after=v["placement"]
            check(not before["split"],"expected native")
            first=v["first_observed"]
            counts[first]+=1
            if after["split"]:
                sig=p.signature(dict(length=after["total"],local=after["row"]))
                flat["match" if sig==bx else "changed"]+=1
            if v["same_input"] and v["same_local"]:
                label=("same" if ax==bx else "changed")+"_zone_"+(
                    "same" if v["same_reduced"] else "changed")+"_sum"
                rows[label]+=1
                if i==0:
                    zero[label]+=1
            if i==0:
                position[first]+=1
                link[first+("_ids_changed" if key in diff else "_ids_same")]+=1
                if key=="request-13":
                    focus=dict(first=first,zone_equal=ax==bx,
                               row=[x["row"] for x in (before,after)],
                               height=[x["total"] for x in (before,after)],
                               local=[x["local"] for x in (before,after)],
                               length=[x["length"] for x in (before,after)])
    check(sum(counts.values())==384 and sum(link.values())==32 and focus,"total")
    return dict(first_observed=counts,same_inputs_and_local=rows,first_row=position,
                first_row_zones=zero,first_row_vs_full_ids=link,request13=focus,
                split_vs_unpadded_estimate=flat)


def audit(d,pin):
    wd=d/"tw19wd"
    f=wd/"tw29-cyclec35-recovered.json"
    check(c.digest(f)==pin and c.digest(Path(p.__file__))==PROBE,"audit or reader")
    s=json.loads(f.read_bytes())
    owner=d.parent/s["owner"]
    check(owner.parent==d.parent and owner.name.startswith("tw29-cyclec35.")
          and (owner/"exit_code").read_text().strip()=="0" and s["control"]==c.CTRL
          and s["diagnostic_only"] and not s["formal"],"owner")
    h=d/"pressure02"
    from recover35 import contexts
    local,ctx,receipts,ctrl,frozen,original=contexts(h)
    check(owner==original,"owner mismatch")
    B=c.private(z.inspect,render=c.render,expected=c.expected)(ctx,owner,"Bobs",receipts)
    base,proof=local.setup(h,frozen,c.COVERAGE)
    A=z.inspect(base,ctrl,"Aobs",proof)
    check(ctx.prompts==base.prompts and ctx.env_sha==base.env_sha,"scope")
    result=p.compare(A[0],B[0])
    check(json.loads(json.dumps(result))==s["comparison"],"free comparison")
    out=classify(A[0][2],B[0][2],z.OBS.fc.KEYS[2:],result["full"]["differences"],p.fx.ANCHORS23)
    check(out["first_observed"]==result["projection"]["measured_anchor_counts"],"probe counts")
    # Avoid attributing token changes to a single probe. Explicitly retain counterexamples.
    cases={}
    for key,v in result["full"]["differences"].items():
        t=result["projection"]["details"][key]
        if t["first_sampled_difference"] is not None and v["first_difference"]!=1:
            continue
        x,y=[arm[0][1]["records"][key] for arm in (A,B)]
        cases[key]=dict(first_changed_anchor=t["first_sampled_difference"],
                        first_hidden_equal=x["hidden"]==y["hidden"],
                        first_logits_equal=x["logits"]==y["logits"],
                        prefill_layout_equal=x["history"]==y["history"],
                        **{k:v[k] for k in ("first_difference","first_slot_change",
                            "first_acceptance_change","first_draft_change","same_draft","roles")})
    return dict(out,audit=pin,owner=owner.name,formal=False,causal_attribution=False,
                cases=cases,first_counts=result["initial"]["counts"],
                first_difference_roles=result["full"]["first_difference_roles"])


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve(),sys.argv[2]),sort_keys=True,allow_nan=False))
