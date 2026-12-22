"""Admit a single Q64 timing diagnostic for the S38 deployment only.

S41-R has no passing receipt. Reconstruct the independent S50 ordered
comparison instead. Never use its native arm as a performance baseline.
The original free-order failure remains a separate result.
"""
import json
from pathlib import Path
import sys

import reopen50 as v
from reopen50 import blob, need, old, sha


PLAN = "662452811e239775bb41cbf5131ce46a9a2da0b2858231144428ff1ef749643c"
PRIOR = "5fcd836539899f9754dc15816e16d2f3e903728bde27a46a22cc96924d462e95"
CONTROL = "1d152503da4c049b3880726c9b011c3a28e5ff9cbaf70998e26967bd04f51b83"
OWNER = "tw50-r2.0W2qwUEZ"
VERIFY = "tw38-lv.auRzbUnF"
SITE = {"tw_capture.py", "tw_lean.py", "tw_live.py", "tw_stream.py", "vtc22.py"}


def require_order(report):
    need(report["owner"] == OWNER and report["ordered_diagnostic_passed"] is True
         and report["ordered_api_only"] is True and report["formal"] is False
         and report["free_pair"] is False, "wrong admission source")
    gates = report["gates"]
    need(set(gates) == old.ORIGINAL | {"capacity_exact"} and len(gates) == 23
         and all(flag is True for flag in gates.values()), "incomplete R agreement")
    need(report["warm"] == 2 and report["measured"] == 32
         and report["state"]["comparable_committed"] == 17408
         and report["state"]["bonus_exact"] is True and report["cache"]["exact"] is True
         and report["execution"]["verified_direct_before_launch"] == 53952
         and report["execution"]["direct_calls"] > 0, "missing output or direct evidence")
    for role, pool in (("B","candidate_pool"), ("R","native_pool")):
        x = report[role]
        m = x["graph"]["measured"]
        full = m["pure_decode"]["FULL"]
        p = report[pool]
        need((p["blocks"],p["per_request"],p["tokens"]) == (892,83,709817)
             and x["coverage_ok"] is True and x["prior_depth_exact"] is True
             and x["sampler"]["committed"] == 17408 and m["emitted"] == 16384
             and full > 0 and m["graph_calls_by_rank"] == [full]*4
             and m["prior_mismatch_by_rank"] == [0]*4, "pool or FULL coverage")


def identity(b, obs, plan, prior):
    pins = plan["plugin_hashes"]
    link = plan["verification"]
    need(plan["mode"] == "measure" and plan["caller_env_matches_A"] is True
         and plan["native"]["peak_http_inflight"] == 32 and plan["native"]["measured_apc"] == 0
         and plan["native"]["pressure"]["preemptions"] == 0
         and set(pins) == SITE and prior["verification"] == link
         and link["owner"] == VERIFY == b["prior"]["owner"]
         and link["manifest_sha256"] == b["prior"]["verify_evidence"]
         and link["plugin_hashes"] == pins and b["prior"]["verified_direct"] == 53952,
         "different model, verification or plugin")
    need(b["owner"] == old.B and b["free_admission"] is True
         and obs["env"]["Q38_WEAVE_MODE"] == "measure" and "Q38_WAVE" not in obs["env"]
         and obs["plugins"] == dict(pins, **{"tw_observe.py":b["observer"]})
         and prior["audit_exit"] == 2 and prior["verification_free_http_exact"] is False,
         "different B observation or missing free result")


def verified(path, pin):
    raw = blob(path)
    need(sha(raw) == pin, "unexpected file "+path.name)
    return json.loads(raw)


def load(h, j, check_dir, run):
    need(check_dir.name == "proof50.CyTXiiKi" and check_dir == Path(v.__file__).resolve().parent
         and sha(blob(check_dir/"launch.sha256")) == CONTROL, "review sources")
    v.c.listing(check_dir,check_dir/"launch.sha256")
    logs = check_dir/"review50"
    need(blob(logs/"identity").split() == [b"2127360", b"702373399"]
         and all(blob(logs/k).strip() == b"0" for k in ("exit","review-exit")), "review exit")
    proof = v.inspect(h,j)
    raw = blob(logs/"result.json")
    need(raw == (json.dumps(proof,sort_keys=True,allow_nan=False)+"\n").encode()
         and (sha(raw)+"  review50/result.json").encode() in blob(logs/"log").splitlines(),
         "independent review drift")
    require_order(proof)
    b = verified(h/"tw41-c3b-audit.json", old.B_AUDIT)
    # inspect() reconstructs the original B plan, manifest and outputs.
    obs = json.loads(blob(h/"tw41-c3b-plan.json"))
    plan = verified(run/"plan.json", PLAN)
    prior = verified(run/"initial-prior.json", PRIOR)
    identity(b, obs, plan, prior)
    return dict(candidate=old.B, ordered_owner=OWNER, comparison_sha256=sha(raw),
                gate_count=len(proof["gates"]), baseline="q64cap-A-natural02.yGux2Bo8",
                prior_free_exact=plan["verification"]["measured_exact"], source_sha256=PLAN,
                allow_single_diagnostic=True, free_lossless=False, formal_pairs=0,
                formal=False, accuracy_permission=False)


if __name__=="__main__":
    print(json.dumps(load(*map(Path,sys.argv[1:])), sort_keys=True,allow_nan=False))
