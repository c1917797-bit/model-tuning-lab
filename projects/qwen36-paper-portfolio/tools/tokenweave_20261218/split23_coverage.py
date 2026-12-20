"""Independent Q32 split + VTC coverage for a sealed service stage.

  split23_coverage.py OWNER PROJECTION_JSON VTC_JSON
  append --verified VERIFY_OWNER --verify-report VERIFY_PROJECTION --verify-vtc VERIFY_VTC
  on a measurement. Reopen the prior's raw receipts. Never promote bypass,
  incomplete layer coverage or new measured geometry to numerical evidence.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import FunctionType

import stack22_coverage as stack
import stack_layout22 as layout
from vtc22_coverage import LAYERS, blob, integer, read, require, rows, sha

SITE=dict(stack.SITE)
SITE.update({"vtc22.py":"b8fa4796fb6294f261ee0b97410dcd6ea6d110fedb55a641640bcb0fcc87806d",
             "tw_live.py":"023685b4343abbc6d46ce12f9d3e6a5eb2a64375a318ef5d47fd95ab96964774"})
REASONS=stack.REASONS|{"split_abi","split_index","split_stale","split_branch"}
for mod,pin in (
    (stack,"b9f519351b6210362ccb3d5e0b691e255aec435422924e9f31524ebcae02f158"),
    (layout,"b26c04378ea21bc96523d709f9f81cf070e8bd4b0ce8e301c1f31f5507ec9628"),
):
    require(sha(blob(Path(mod.__file__)))==pin,"split coverage dependency")


def bind(fn,**bindings):
    return FunctionType(fn.__code__,dict(fn.__globals__,**bindings),fn.__name__)


# No code is imported from the deployment. Preserve all original output
# placement checks, including independent layer IDs, direct layout and identity.
_merge=bind(layout.check_worker,_check_worker=bind(layout._check_worker,SITE=SITE))


def check_worker(data,rank,mode,pid):
    events=_merge(data,rank,mode,pid)
    for r in events:
        s=r["split23"]
        layers,fallback,views=s["layers"],s["fallback"],s["view_counts"]
        require(set(s)=={"layers","parts","views","copies","checked","failed","fallback","view_counts"}
                and isinstance(layers,list) and all(integer(i) for i in layers)
                and layers==[i for i in LAYERS if i in layers]
                and isinstance(fallback,dict) and set(fallback)<=REASONS
                and all(integer(n) and n>0 for n in fallback.values())
                and len(layers)+sum(fallback.values())==48, "split layer inventory")
        # Six chunks per complete layer. Both QKV chunks are private. At
        # most one view per gate pair can keep storage_offset equal to zero.
        require(isinstance(views,list) and len(views)==len(layers)
                and all(integer(n) and 0<=n<=2 for n in views)
                and all(integer(s[k]) for k in ("parts","views","copies","checked"))
                and s["views"]==sum(views) and s["copies"]+s["views"]==s["parts"]==6*len(layers)
                and (not layers or (r["shape"] is not None and r["readbacks"]==1)),
                "split geometry or accounting")
        require(s["failed"]==[] and s["checked"]==(s["parts"] if mode=="verify" else 0),
                "split numerical receipt")
    return events


def arm(owner,report,vtc):
    owner,report,vtc=map(Path,(owner,report,vtc))
    logged=[]
    def capture(data,rank,mode,pid):
        events=check_worker(data,rank,mode,pid)
        if rank==0:
            logged.extend(events)
        return events
    verify_trace=bind(stack.base.inspect,SITE=SITE,check_worker=capture)
    doc=verify_trace(owner,report,vtc)
    projection=read(report)
    mode=doc["mode"]
    verify=mode=="verify"
    trace=owner/"candidate"/"q38_weave"
    for rank in range(4):
        name=f"rank-{rank}.jsonl"
        raw=blob(trace/name)
        require(sha(raw)==doc["projection_worker_sha256"][name],"projection changed")
        _,*calls=rows(raw)
        for r in calls:
            require(r["k"]==((r["n"]+576)//1152)*384,"three-piece split")
            if verify:
                require(r["input_checks"]==189 and r["input_failed"]==[], "ALT input check")
            else:
                require(not {"input_checks","input_failed","checks","failed"}.intersection(r),
                        "verification in timing")
    require(len(logged)==doc["steps"] and len(logged)>0,"split trace")
    geometry,merged=set(),set()
    fallback=Counter()
    totals=Counter()
    missing=[]
    for r in logged:
        s=r["split23"]
        fallback.update(s["fallback"])
        totals.update({k:s[k] for k in ("parts","views","copies","checked")})
        totals["layers"]+=len(s["layers"])
        totals["zero_view_layers"]+=s["view_counts"].count(0)
        if s["layers"]!=LAYERS or s["fallback"] or s["views"]==0:
            missing.append(r["step"])
        if r["shape"] is not None:
            shape=tuple(r["shape"])
            geometry.update((shape,i,count) for i,count in zip(s["layers"],s["view_counts"]))
            merged.update((shape,i) for i in r["hits"])
    require(totals["layers"]+sum(fallback.values())==len(logged)*48
            and totals["parts"]==6*totals["layers"]
            and totals["checked"]==(totals["parts"] if verify else 0),"split totals")
    doc.update(split23={k:4*v for k,v in totals.items()},
               split_fallback_per_rank=dict(fallback),
               incomplete_split_steps=missing,
               complete_split_and_merge=not missing and doc["all_observed_edges_direct"]
                                        and len(logged)==projection["total_mixed"]==70,
               numerical_credit_for_fallback=False,
               source_sha256=sha(blob(Path(__file__))),
               owner=owner.name,selected_rows=projection["selected_rows"],
               actual_input_checks=projection["boundary_checks"] if verify else 0,
               proof_scope="same-input split, merge and projection" if verify else "execution coverage only")
    return doc,geometry,merged


def inspect(owner,report,vtc,verified=None,verify_report=None,verify_vtc=None):
    doc,geometry,merged=arm(owner,report,vtc)
    inputs=(verified,verify_report,verify_vtc)
    if doc["mode"]=="verify":
        require(not any(inputs),"verify must not inherit another verdict")
    else:
        require(all(inputs) and Path(verified).resolve()!=Path(owner).resolve()
                and Path(verified).resolve().parent==Path(owner).resolve().parent,
                "separate same-scope verification required")
        prior,known,writes=arm(*inputs)
        require(prior["mode"]=="verify" and prior["complete_split_and_merge"],
                "incomplete prior verification")
        new=sorted(geometry-known)
        missed=sorted(merged-writes)
        widths=sorted(set(doc["selected_rows"])-set(prior["selected_rows"]))
        doc.update(verification_owner=prior["owner"],
                   verification_projection_sha256=prior["projection_sha256"],
                   verification_vtc_sha256=prior["direct_sha256"],
                   unverified_split_shape_layer_view_count=len(new),
                   unverified_split_shapes=sorted({s for s,_,_ in new}),
                   unverified_merge_shape_layer_count=len(missed),
                   unverified_merge_shapes=sorted({s for s,_ in missed}),
                   unverified_projection_rows=widths,
                   prior_shape_coverage_complete=not (new or missed or widths))
    doc["coverage_complete"]=doc["complete_split_and_merge"] and doc.get("prior_shape_coverage_complete",True)
    return doc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("owner","report","vtc","--verified","--verify-report","--verify-vtc"):
        parser.add_argument(key,type=Path)
    result=inspect(**vars(parser.parse_args()))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if not result["coverage_complete"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
