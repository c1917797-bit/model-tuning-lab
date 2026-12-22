"""Reopen S41 B and the single S46 R2 ordered native diagnostic.

python3 -B reopen47.py "$H" "$J"       # deploy next to coverage43.py
Exit 0 means ordered diagnostics only, 2 a reconstructed rejection, 1
incomplete or inconsistent evidence. Only plan and audit may execute.
No model service, device lease, acceptance or timing permission.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import coverage43 as c
from coverage43 import blob, need, sha


COVERAGE = "54243b6b80e98cf3825e29798f6efae49a3c7cc90647bb5cef33d35d370bf0ed"
B = "tw41-c3b.DLbb60jg"
B_AUDIT = "3eecc9ac30064c0df8c11aa01dfb02ad7e4e350a0f512192c37fdbe1137cf721"
B_LIST = "b50e118edf5000b25e7ff8321c51b2fe67d7fb8f6b0cd06ffa4f8ce81e01f77c"
J_LAUNCH = "64a41e36ef4998feac5eaf7fb118f1c069001d71ae40bb0d73e49bebb066d244"
PINS = {
    "capacity46.py": "264263ce57219bce465029c9d9427d21a93a419e295bf7b93ae736226a18d93f",
    "tw_capacity.py": "193c114efd41a83119a4fe4070268eed4839dec32e1b8ff7dd3c112f9b093c2f",
    "plan.json": "08a51838611df79d46a6f092b09b9d7029e6def9eb5fd02978666d0d119355fd",
    "relay46.sh": "a7e102db234c060a8dbbc9a8339056a0e5d072bbe9d58d624b99ff48a57c9a8f",
}
ORIGINAL = frozenset("""all_sampler_rows committed_state coverage covered_C events
    first_appearance first_hidden first_logits focus_all_rows focus_hidden focus_logits
    gdn_coverage layout output outputs projection_same_after projection_same_before
    projection_same_input projection_same_placement warm_first_hidden warm_first_logits
    cache_exact""".split())
TARGET, RESERVE = 709817, 495452160
SCOPE = dict(diagnostic_only=True, ordered_api_only=True, formal=False,
             formal_performance=False, performance_credit=False, timing_authorized=False,
             lossless_credit=False, full_state_credit=False, free_pair=False,
             causal_attribution=False, numerical_gate_passed=False, task_accuracy=False)


def helpers(h, j):
    helper = Path(__file__).resolve().with_name("coverage43.py")
    need(Path(c.__file__).resolve() == helper and sha(blob(helper)) == COVERAGE,
         "wrong coverage43 helper")
    need(not h.is_symlink() and not j.is_symlink(), "linked helper")
    h, j = h.resolve(strict=True), j.resolve(strict=True)
    need(h.name == "tw41-cache.7FXX4Eoi" and j.name == "tw46-cap.peEoMEGs"
         and h.parent == j.parent, "helper scope")
    need(sha(blob(h/"launch.sha256")) == c.LAUNCH and
         sha(blob(j/"launch.sha256")) == J_LAUNCH, "launcher lists")
    _, old = c.listing(h, h/"launch.sha256")
    _, new = c.listing(j, j/"launch.sha256")
    need(all(old.get(h/k) == v for k, v in c.SOURCES.items())
         and new == {j/k: v for k, v in PINS.items()}, "helper files")
    need(sha(blob(h/"tw41-c3b-audit.json")) == B_AUDIT
         and sha(blob(h/(B+".evidence"))) == B_LIST, "wrong S41 B receipt")
    return h, j


def terminal(j):
    relay = j/"relay46"
    need(not relay.is_symlink() and blob(relay/"identity").split() == [b"2115811", b"702065005"],
         "S46 relay owner")
    owners = list(j.parent.parent.glob("tw46-r1.*"))
    need(len(owners) == 1 and owners[0].is_dir() and not owners[0].is_symlink()
         and re.fullmatch(r"tw46-r1\.[a-zA-Z0-9_-]+", owners[0].name), "S46 owner inventory")
    owner = owners[0]
    need(blob(owner/"exit_code").strip() == b"0", "unfinished or failed MAIN owner")
    status = blob(j/"audit-exit").strip()
    need(status in (b"0", b"2") and status == blob(relay/"exit").strip(),
         "no complete S46 audit or relay exit conflict")
    path = j/(owner.name+".evidence")
    listing, _ = c.listing(owner, path, full=True)
    main, audit = sha(blob(owner/"SHA256SUMS")), sha(blob(j/"audit.json"))
    text = blob(relay/"log").splitlines()
    for pin, name in ((listing, str(path)), (main, "SHA256SUMS"), (audit, "audit.json")):
        need((pin+"  "+name).encode() in text, "missing relay receipt")
    return owner, int(status), dict(owner=owner.name, main_sha256=main, listing_sha256=listing,
                                   audit_sha256=audit, plan_sha256=PINS["plan.json"])


def rebuild(h, j, owner, action, status):
    need(action in ("plan", "audit") and (status == 0 or action == "audit" and status == 2),
         "read-only diagnostic")
    d = j.parent
    work = d/"tw38-oracle.PYEzbwtI"
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1,2,3",
               PYTHONPATH=os.pathsep.join(map(str, (h, work, d/"tw19wd", d/"tw22paper"))))
    env.pop("QWEN_RUN_EVIDENCE", None)
    argv = [sys.executable, "-B", j/"capacity46.py", action, "R", "--work", work,
            "--proof", work/"tw38-lv-proof.json", "--pin", c.PROOF,
            "--candidate", d.parent/B]
    if action == "audit":
        argv += ["--owner", owner]
    saved = blob(j/(action+".json"))
    process = subprocess.run(argv, cwd=j, env=env, capture_output=True, check=False)
    need(process.returncode == status and process.stdout == saved, "S46 "+action+" drift")
    return json.loads(saved)


def arm(doc, scan, is_candidate):
    """Report warmup separately. Count actual graph replays per target rank."""
    sampler, cache, obs = doc["sampler"], doc["cache_summary"], doc["observed"]
    need(sampler["owner"] == cache["owner"] == obs["owner"] == doc["owner"]
         and sampler["source"] == cache["source"] == doc["observer"]
         and cache["candidate"] is is_candidate and cache["ranks"] == 4
         and cache["layers"] == 64 and cache["hashes"] == cache["steps"] * 4 * 128
         and cache["steps"] == sampler["steps"]
         and cache["target_active_writes_only"] is True and cache["graph_internals"] is False
         and cache["draft_model_state"] is False and sampler["warmup"] == 1024
         and sampler["measured"] == 16384 and sampler["committed"] == obs["matched_http_tokens"] == 17408,
         "sampler or cache coverage")
    graph = {}
    mismatches = 0
    for phase, tokens in (("warmup", 1024), ("measured", 16384)):
        part = scan[phase]
        ranks, calls = part["ranks"], part["pure_decode"]
        need(len(ranks) == 4 and part["emitted"] == tokens and
             calls["FULL"] + calls["NONE"] == part["steps"]["pure_decode"],
             "missing graph cohort")
        graph[phase] = dict(steps=part["steps"], emitted=tokens, pure_decode=calls,
                            widths=part["pure_decode_widths"],
                            graph_calls_by_rank=[s["replay_calls"] for s in ranks],
                            prior_mismatch_by_rank=[s.get("prior_mismatch", 0) for s in ranks],
                            speculative_rows_by_rank=[s.get("observed_1", 0)+s.get("observed_2", 0)
                                                      for s in ranks])
        mismatches += sum(graph[phase]["prior_mismatch_by_rank"])
    need(cache["prior_depth_exact"] is (mismatches == 0), "prior-depth evidence drift")
    measured = graph["measured"]
    full = measured["pure_decode"]["FULL"]
    coverage = bool(full > 0 and measured["graph_calls_by_rank"] == [full]*4
                    and min(measured["speculative_rows_by_rank"]) > 0 and mismatches == 0)
    return dict(graph=graph, coverage_ok=coverage, prior_depth_exact=cache["prior_depth_exact"],
                sampler=sampler, active_cache_hashes=cache["hashes"],
                states_over_ranks=cache["totals_over_ranks"])


def direct(b):
    summary = b["observed"]
    v = summary["vtc22"]
    fallback = sum(v["fallback_per_rank"].values()) * 4
    need(b["prior"]["verified_direct"] == 53952 and b["prior"]["proof_sha256"] == c.PROOF
         and not summary["uncovered_rows"] and v["unverified_shape_layer_count"] == 0
         and v["direct_calls"] > 0 and v["verified_calls"] == 0
         and v["direct_calls"] + fallback == v["steps"]*48*4
         and v["measured_projection_steps_per_rank"] == 1
         and v["boundary_checks_in_measure"] == 0
         and v["inferred_projection_steps"] == summary["eligible_steps"] > 0,
         "candidate direct coverage")
    return dict(verified_direct_before_launch=b["prior"]["verified_direct"],
                direct_calls=v["direct_calls"], fallback_calls=fallback,
                fallback_per_rank=v["fallback_per_rank"], steps=v["steps"],
                inferred_projection_steps=v["inferred_projection_steps"],
                measured_projection_steps_per_rank=v["measured_projection_steps_per_rank"],
                boundary_checks_in_measure=0, verified_calls_in_measure=0)


def judge(r, status, left, right):
    gates, state, cache = r["gates"], r["state"], r["cache"]
    need(len(ORIGINAL) == 22 and set(gates) == ORIGINAL | {"capacity_exact"}
         and all(type(value) is bool for value in gates.values()), "22+1 gate inventory")
    a, b = r["native_capacity"], r["candidate_capacity"]
    need(b == r["binding"]["capacity46"]["candidate"] and b["tokens"] == TARGET
         and not b["profile_markers"] and a["profile_markers"]
         and set(a["profile_markers"]) == {RESERVE}
         and r["capacity_target_tokens"] == TARGET and r["profile_control_bytes"] == RESERVE
         and r["capacity_helper_sha256"] == PINS["tw_capacity.py"], "capacity evidence")
    equal = a["tokens"] == b["tokens"] == TARGET
    http = r["alignment"]["http"]
    matched = http["warm_exact"] == 2 and http["measured_exact"] == 32
    need(gates["capacity_exact"] is r["capacity_match"] is equal
         and gates["output"] is gates["outputs"] is matched
         and gates["cache_exact"] is cache["exact"]
         and gates["all_sampler_rows"] is state["ordered_exact"]
         and gates["committed_state"] is state["committed_exact"]
         and gates["layout"] is state["same_layout"] is r["alignment"]["same_layout"]
         and state["committed"] == 17408 and r["replay_exact"] is all(gates.values())
         and r["replay_exact"] is (status == 0), "inconsistent replay gates")
    actual = left["coverage_ok"] and right["coverage_ok"]
    if r["replay_exact"]:
        need(not state["differing_positions"] and state["bonus_exact"] is True
             and state["comparable_committed"] == 17408 and not cache["differences"]
             and cache["prior_depth_exact"] is True, "false state acceptance")
    passed = r["replay_exact"] and actual
    return dict(status="ordered_diagnostic_passed" if passed else "ordered_diagnostic_rejected",
                ordered_diagnostic_passed=passed, replay_exact=r["replay_exact"],
                gates=gates, original_passed=sum(gates[k] for k in ORIGINAL),
                failed_gates=sorted(k for k, v in gates.items() if not v), coverage_ok=actual,
                capacity_tokens=dict(B=b["tokens"], R=a["tokens"]), capacity_match=equal,
                profile_marker_count=len(a["profile_markers"]),
                warm_exact=http["warm_exact"], measured_exact=http["measured_exact"],
                cache=cache, state=state, matched_measured_events=r["alignment"]["measured_matches"],
                projection_totals=r["logical_rows"]["totals"], focus_agreements=r["focus_agreements"])


def inspect(h, j):
    h, j = helpers(h, j)
    owner, status, receipt = terminal(j)
    b_owner, b, baseline = c.phase(h, "tw41-c3", "B")
    need(b_owner.name == B and baseline["audit_sha256"] == B_AUDIT
         and baseline["listing_sha256"] == B_LIST and b["coverage"] is True
         and b["free_admission"] is True, "candidate identity")
    plan = rebuild(h, j, owner, "plan", 0)
    r = rebuild(h, j, owner, "audit", status)
    need(plan["binding"] == r["binding"] and r["source"] == B and r["owner"] == owner.name
         and r["launcher"] == plan["launcher"] == PINS["capacity46.py"]
         and plan["sources41"] == r["sources41"] == b["sources41"]
         and r["observer"] == plan["observer"] == b["observer"]
         and r["prior"] == plan["prior"] == b["prior"]
         and r["candidate_cache"] == b["cache_summary"] and r["Bobs"] == b["observed"]
         and r["Aobs"] == r["observed"] and r["ordered_api_only"] is True
         and r["formal"] is False and r["formal_performance"] is False
         and r["free_pair"] is False and r["diagnostic_only"] is True, "S41/S46 binding")
    left = arm(b, baseline.pop("coverage"), True)
    right = arm(r, c.read_traces(owner/"Aobs", r), False)
    left.update(baseline, owner=B)
    right.update(receipt)
    return dict(SCOPE, **judge(r, status, left, right), B=left, R=right,
                source_sha256=dict(S41=c.LAUNCH, S46=J_LAUNCH, coverage43=COVERAGE),
                candidate_execution=direct(b), cache_scope="active writes of the target model only",
                graph_scope="observed target forward replay calls per rank")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("H", type=Path)
    parser.add_argument("J", type=Path)
    args = parser.parse_args()
    try:
        report = inspect(args.H, args.J)
    except (OSError, KeyError, TypeError, IndexError, ValueError, subprocess.SubprocessError) as exc:
        # Never include raw model data, prompt values or child stderr.
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        report = dict(SCOPE, status="incomplete_evidence", reason=reason,
                      ordered_diagnostic_passed=False)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        return 1
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["ordered_diagnostic_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
