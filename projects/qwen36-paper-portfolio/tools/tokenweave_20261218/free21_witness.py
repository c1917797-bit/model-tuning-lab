"""Read-only Q32 witness check on free schedules. No service is launched.

Use A1 vs true ALT-return verify as the fixed comparison. For each of its
first mismatches, consult other complete streams *only* while they still
share the exact generated prefix. Keep every failure in the denominator.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import free21 as shadow
import free_compare as fc
from q64_audit import check, closed, read

ALT_OWNER="tw19-av32.2rn76KTS"
ALT_RECEIPT="ed172e854f5776a54eeb0393590380b5694995e6e0e99b9ce76cd1bbd74f7bd8"
ALT_REPORT="69882bde9f3efcf4d8cb0fb131f6db275839f9249ec6055e057c06a841f35f48"
NATIVE={
    "A1":("ppas-q32-A-probe02.zpMY6PPS",
          "b91376e42ced255768a784709990295bbe18f7a5c87e77c1b16f7b06dd3a64a0",
          "3d9d548ed4916bb854ce4afbf337be5949c8ab84c6e66a58bd8d6d5e112da557"),
    "A2":("tw19-a32-r2.1ZS7mGtE",
          "2a358dd4644336b6cc6c14976cd9258d7e36d1cb21485165fb5741c26b94822b",
          "171f83745acc89af4935be49ef3edc9648da95df67b5520183e3729b41e91791"),
}


def streams(ctx,root):
    # Re-open after independent service/worker inspection, bind every SSE.
    folder=root/"client"
    result=read(folder/"CLIENT_RESULT.json")
    check(result["concurrency"]==32 and not result["error"] and
          len(result["warmups"])==2 and len(result["measured"])==32,"client scope")
    rows=[fc.case(folder/k,s,ctx.length,i>=2)
          for i,(k,s) in enumerate(zip(fc.KEYS,result["warmups"]+result["measured"]))]
    release=result["release_ns"]
    check(rows[0]["end"]<=rows[1]["submit"]<=rows[1]["end"]<=release<=min(r["submit"] for r in rows[2:])
          and max(r["submit"] for r in rows[2:])<min(r["first"] for r in rows[2:]),"HTTP barrier")
    return rows


def signature(rows):
    return shadow.sha("".join(row["sse"] for row in rows).encode())


def classify(a,b,witness):
    check(len(a)==len(b)==len(witness)==512,"short stream")
    i=fc.first_diff(a,b)
    check(i is not None,"no difference to witness")
    if a[:i-1]!=witness[:i-1]:
        return "earlier_divergence"
    if witness[i-1]==b[i-1]:
        return "same_as_ALT"
    return "same_as_A1" if witness[i-1]==a[i-1] else "third_choice"


def analyze(runs):
    check(set(runs) in ({"A1","A2","Aobs","ALT"},{"A1","A2","Aobs","ALT","shadow"}),
          "wrong witness arms")
    check(all(len(rows)==34 and len(set(r["response"] for r in rows))==34 and
              all(len(r["ids"])==512 for r in rows) for rows in runs.values()),"incomplete streams")
    check(len({signature(rows) for rows in runs.values()})==len(runs),"duplicate raw response set")
    controls={k:v for k,v in runs.items() if k not in ("A1","ALT")}
    counts={k:Counter() for k in controls}
    found=Counter()
    details={}
    exact=Counter()
    for i,key in enumerate(fc.KEYS):
        a,b=runs["A1"][i]["ids"],runs["ALT"][i]["ids"]
        check(len({(v[i]["request"],v[i]["cached"]) for v in runs.values()})==1,"input/APC mismatch")
        if i<2:
            continue
        for role,rows in runs.items():
            if role!="ALT":
                exact[role]+=int(rows[i]["ids"]==b)
        d=fc.first_diff(a,b)
        if d is None:
            continue
        relations={role:classify(a,b,rows[i]["ids"]) for role,rows in controls.items()}
        for name,value in relations.items():
            counts[name][value]+=1
        if relations["A2"]=="same_as_ALT":
            label="unmodified_native"
        elif relations["Aobs"]=="same_as_ALT":
            label="native_with_observer_only"
        elif relations.get("shadow")=="same_as_ALT":
            label="shadow_only"
        else:
            label="no_witness"
        found[label]+=1
        details[key]=dict(first_difference=d,first_match_source=label,relations=relations)
    check(len(details)==32-exact["A1"]==sum(found.values()),"lost a mismatch")
    return dict(measured_exact_vs_ALT=exact,strict_mismatch_count=len(details),
                first_mismatch_witness=found,by_control=counts,details=details)


def replay(helpers,owner):
    ctx,a=shadow.setup(helpers)
    proof=shadow.alt.verify(ctx,ctx.scope/ALT_OWNER,helpers,None)
    check(proof["receipt_sha256"]==ALT_RECEIPT and proof["report_sha256"]==ALT_REPORT,
          "historical ALT receipt changed")
    runs={"ALT":streams(ctx,ctx.scope/ALT_OWNER/"candidate"),"Aobs":a["rows"]}
    owners={"Aobs":shadow.CONTROL_OWNER,"ALT":ALT_OWNER}
    check(signature(a["rows"])==a["summary"]["sse_set_sha256"],"observed native drift")
    for role,(name,pin,sse) in NATIVE.items():
        path=ctx.scope/name
        closed(path)
        doc=fc.load(path,role)
        check(doc["info"]["plan_sha256"]==pin and doc["info"]["sse_set_sha256"]==sse and
              doc["ident"][2:]==(ctx.pins,ctx.env_sha),"native control changed")
        runs[role]=doc["rows"]
        owners[role]=name
    if owner:
        audited=shadow.audit(ctx,a,owner)
        check(audited["raw_sampler_coverage_passed"],"raw sampler mismatch")
        runs["shadow"]=streams(ctx,owner/"Bobs")
        check(signature(runs["shadow"])==audited["Bobs"]["sse_set_sha256"],"shadow SSE drift")
        owners["shadow"]=owner.name
    result=analyze(runs)
    check(result["measured_exact_vs_ALT"]["A1"]==21,"previous ALT verdict changed")
    return dict(owners=owners,sse_set_sha256={k:signature(v) for k,v in runs.items()},
                input_length=32768,output_length=512,bs=32,token_base=1,
                report_sha256=proof["report_sha256"],formal_performance=False,
                same_schedule_certified=False,causal_attribution=False,numerical_gate_passed=False,
                limitation="An observed native token on the same prefix cannot establish "
                           "equal internal state, equal scheduling or a lossless candidate.",
                **result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helpers",required=True,type=Path)
    parser.add_argument("--owner",type=Path,help="optional closed free21 shadow owner")
    args=parser.parse_args()
    doc=replay(args.helpers.resolve(strict=True),args.owner.resolve(strict=True) if args.owner else None)
    print(json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False))


if __name__=="__main__":
    main()
