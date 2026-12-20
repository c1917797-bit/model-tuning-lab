"""Independent four-rank coverage for the Q64 ALT + guarded VTC deployment.

  guard23_coverage.py projection OWNER Q64_REPORT > PROJECTION_JSON
  DEPLOY/vtc22_audit.py OWNER PROJECTION_JSON > VTC_JSON
  guard23_coverage.py OWNER Q64_REPORT VTC_JSON [--layout SV64_LAYOUT_JSON]

Run from the evidence helper directory alongside the pinned Q64 auditors.
The sealed older verification determines admission only. Each measurement
must still cover its actual writes in the new deployment's own verify run.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import FunctionType, SimpleNamespace

import stack64_coverage22 as q64
import stack_layout22 as layout22
import vtc22_guard as guard
from vtc22_coverage import blob, require, sha


HERE = Path(__file__).resolve().parent
LAYOUT = HERE.parent/"tw22stack64"/"tw22-sv64-layout.json"
SITE = dict(q64.SITE)
SITE.update({
    "tw_live.py":"5dfcdb20b1c5b12059065e00164cdc54da4adbbf50dca51bdfba38afdcade366",
    "vtc22.py":"6d0f6a53b28918d5c0804369dfc947c5c854e3a8e401683d3b3ce33bb5a0188c",
})
for module, pin in (
    (q64,"9492b8b16c59bc304c9f8ba02c896fa328ba206a46685c3a50faca694047cd77"),
    (layout22,"b26c04378ea21bc96523d709f9f81cf070e8bd4b0ce8e301c1f31f5507ec9628"),
    (guard,"25a9b5c525ad79b6fc06a065fab19b66e929ec7e39d702f750a9b04cd55d59a6"),
):
    require(sha(blob(Path(module.__file__)))==pin,"coverage source changed")


def policy(owner,layout=LAYOUT):
    """Rebuild the exact worker from four original rank receipts without importing it."""
    prior=Path(owner).parent/guard.OWNERS["verify"][0]
    proven=frozenset(guard.allowed(prior,Path(layout)))
    require(len(proven)==25 and sha(guard.render(proven))==SITE["vtc22.py"],
            "guard geometry or worker drift")
    return proven


def bind(fn,**bindings):
    # Private globals preserve the old verifier for the prior and the new
    # verifier for all current workers, including the run reopened by measure.
    return FunctionType(fn.__code__,dict(fn.__globals__,**bindings),fn.__name__)


_base=bind(layout22._check_worker,SITE=SITE,
           REASONS=q64.stack.REASONS|{"unverified_shape"})
_layout=bind(layout22.check_worker,_check_worker=_base)
_project=bind(q64.projection_worker,SITE=SITE)
reopen=bind(q64.reopen,SITE=SITE,projection_worker=_project)
receipt=bind(q64.receipt,SITE=SITE,reopen=reopen)
projection=bind(q64.projection,receipt=receipt)


def check_worker(data,rank,mode,pid,proven):
    events=_layout(data,rank,mode,pid)
    for r in events:
        outside=r["shape"] is not None and tuple(r["shape"]) not in proven
        denied="unverified_shape" in r["fallback"]
        require(outside==denied,"guard admission disagreement")
        if denied:
            require(r["fallback"]=={"unverified_shape":48} and not r["hits"]
                    and r["checked"]==0 and r["failed"]==[] and r["readbacks"]==1,
                    "guard requires full bypass")
    return events


def inspect(owner,report,vtc,layout=LAYOUT):
    proven=policy(owner,layout)
    records={}

    def worker(data,rank,mode,pid):
        events=check_worker(data,rank,mode,pid,proven)
        if rank==0:
            require(mode not in records,"unexpected duplicate arm")
            records[mode]=events
        return events

    # Both direct() calls still compare all four ranks, align the timeline,
    # and keep the new verify-vs-measure shape/layer and projection checks.
    direct=bind(q64.direct,stack=SimpleNamespace(check_worker=worker))
    audit=bind(q64.inspect,SITE=SITE,receipt=receipt,reopen=reopen,direct=direct)
    result=audit(owner,report,vtc)
    mode=result["mode"]
    require("verify" in records and result["steps"]==len(records[mode])
            and result["direct_calls"]>0
            and result["direct_calls"]+4*sum(result["fallback_per_rank"].values())==
                result["steps"]*48*4, "guard coverage accounting")
    denied=[r for r in records[mode] if "unverified_shape" in r["fallback"]]
    shapes=Counter(",".join(map(str,r["shape"])) for r in denied)
    require(result["fallback_per_rank"].get("unverified_shape",0)==len(denied)*48,
            "guard bypass count")
    result.update(source_sha256=sha(blob(Path(__file__))),
                  numerical_credit_for_fallback=False,
                  supplemental_layout_accounting=True,
                  guard_verification_owner=guard.OWNERS["verify"][0],
                  guard_layout_sha256=guard.OWNERS["verify"][1],
                  guard_allowed_shapes=sorted(proven),
                  guard_bypass_observed=bool(denied),
                  guard_bypass_steps=[r["step"] for r in denied],
                  guard_bypass_calls=4*48*len(denied),
                  guard_bypass_shape_steps=dict(shapes))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("third")
    parser.add_argument("--layout",type=Path,default=LAYOUT)
    args=parser.parse_args()
    if args.first=="projection":
        answer=projection(args.second,args.third)
    else:
        answer=inspect(args.first,args.second,args.third,args.layout)
    print(json.dumps(answer,sort_keys=True,allow_nan=False))
    if answer.get("prior_shape_coverage_complete") is False:
        raise SystemExit(2)


if __name__=="__main__":
    main()
