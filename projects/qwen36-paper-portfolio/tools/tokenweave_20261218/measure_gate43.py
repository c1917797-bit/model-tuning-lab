"""Admit exactly one uninstrumented S38 Q64 diagnosis after sealed S41 R/B.

No free-order success or formal performance credit is granted. The native
control is reconstructed by q64_live from its full prior SSE evidence.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys
import coverage43 as cache

B="tw41-c3b.DLbb60jg"
B_AUDIT="3eecc9ac30064c0df8c11aa01dfb02ad7e4e350a0f512192c37fdbe1137cf721"
PLAN="662452811e239775bb41cbf5131ce46a9a2da0b2858231144428ff1ef749643c"
REQUIRED=set("""all_sampler_rows committed_state coverage covered_C events first_appearance first_hidden first_logits focus_all_rows focus_hidden focus_logits gdn_coverage layout output outputs projection_same_after projection_same_before projection_same_input projection_same_placement warm_first_hidden warm_first_logits cache_exact""".split())


def check(ok,why):
    if not ok:
        raise ValueError(why)


def gate(proof,b,r,measure):
    check(proof["coverage_ok"] is True and proof["paired"] is True
          and proof["cache_exact"] is True and proof["replay_exact"] is True,
          "coverage or replay")
    check(r["replay_exact"] is True and set(r["gates"])==REQUIRED
          and all(v is True for v in r["gates"].values()), "ordered agreement")
    check(r["state"]["ordered_exact"] is True and r["state"]["committed_exact"] is True
          and r["state"]["bonus_exact"] is True and not r["state"]["differing_positions"]
          and r["state"]["committed"]==17408 and r["cache"]["exact"] is True
          and not r["cache"]["differences"], "state drift")
    for side in ("B","R"):
        observed=proof[side]
        x=observed["coverage"]["measured"]
        check(x["emitted"]==16384 and x["pure_decode"]["FULL"]>0
              and observed["prior_depth_exact"] is True and len(x["ranks"])==4
              and all(rank["prior_mismatch"]==0 and rank["replay_calls"]==x["pure_decode"]["FULL"]
                      for rank in x["ranks"]), "missing active main steps")
    check(b["owner"]==r["source"]==B and r["owner"]!=B and r["ordered_api_only"] is True
          and b["free_admission"] is True and b["coverage"] is True
          and b["sampler"]["committed"]==r["sampler"]["committed"]==17408
          and b["observed"]["matched_http_tokens"]==r["observed"]["matched_http_tokens"]==17408
          and b["prior"]["verified_direct"]==53952,"original verification and request coverage")
    check(measure["mode"]=="measure" and measure["caller_env_matches_A"] is True
          and measure["verification"]["owner"]==b["prior"]["owner"]
          and measure["verification"]["manifest_sha256"]==b["prior"]["verify_evidence"]
          and measure["verification"]["plugin_hashes"]==measure["plugin_hashes"],
          "measurement identity")


def load(h,plan):
    proof=cache.inspect(h,"tw41-c3","R")
    check(proof["B"]["audit_sha256"]==B_AUDIT,"unrelated B")
    def doc(path,pin):
        data=cache.blob(path)
        check(sha256(data).hexdigest()==pin,"evidence changed")
        return json.loads(data)
    b=doc(h/"tw41-c3b-audit.json",B_AUDIT)
    r=doc(h/"tw41-c3r-audit.json",proof["R"]["audit_sha256"])
    obs=doc(h/"tw41-c3b-plan.json",proof["B"]["plan_sha256"])
    measure=doc(plan,PLAN)
    gate(proof,b,r,measure)
    check(obs["env"]["Q38_WEAVE_MODE"]=="measure" and
          obs["plugins"]==dict(measure["plugin_hashes"],**{"tw_observe.py":b["observer"]}),
          "candidate does not match observed version")
    return dict(order_checked=proof,native=r["owner"],candidate=B,measure_plan_sha256=PLAN,
                matched_admission_only=True,free_verified=False,
                diagnostic_only=True,formal=False,task_accuracy=False)


if __name__=="__main__":
    print(json.dumps(load(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
