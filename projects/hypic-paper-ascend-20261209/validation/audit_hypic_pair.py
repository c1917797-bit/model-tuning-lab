"""Audit one matched native-MTP1 / dev5 L0 pair on the frozen 34 streams.

Exit 0 only for a comparable, complete pair with exact output IDs. Timing
receipts establish execution, never per-value equality or a three-pair win.
"""
import argparse
import json
from pathlib import Path
import sys

import audit_hypic_34 as gate
from audit_hypic_34 import read, require, sha


def qualification(path, source):
    payload = path.read_bytes()
    record = json.loads(payload)
    require(record["schema"] == "qwen38.c32.candidate-qualification/v1"
            and record["actual_candidate_checks_passed"] is True, "missing qualification")
    ref = record["independent_evidence"]
    raw = (path.parent / ref["path"]).read_bytes()
    require(len(raw) == ref["bytes"] and sha(raw) == ref["sha256"], "qualification evidence drift")
    evidence = json.loads(raw)
    strict, prior = evidence["strict"], evidence["c32"]
    require(strict["full_layer_skipped"] == 0 and strict["routes"], "missing document proof")
    for key in ("auto", "shift", "negative", "long-hot", "long-full"):
        check = strict["checks"][key]
        require(check["matched"] == (512 if key.startswith("long-") else 8), "strict coverage")
    require(strict["checks"]["long-hot"]["id22"] == strict["checks"]["long-full"]["id22"] == 11451,
            "token 22 not recovered")
    require(prior["frozen_input_sha256"] == gate.INPUT and prior["full_token_match"] is True
            and prior["stream_matches"] == 34 and prior["first_difference"] is None
            and not prior["mismatches"], "long correctness")
    scope = prior["hypic"]
    require(scope["source_sha256"] == source and scope["measured_requests_hit"] > 0
            and scope["status"] in ("VERIFIED_L0_NORM_ONLY", "VERIFIED_L0_NORM_AND_PROJECTIONS")
            and scope["skipped_measured_rows"] == 0 and scope["full_prefill_handoff"] is False,
            "missing verified dev5 execution")
    return sha(payload), scope


def plan(root, name, args, qualification_sha, document):
    entry = read(root/"ENTRY_PLAN.json")
    client = read(root/"client"/"ENTRY_PLAN.json")
    require(all(entry[k] == client[k] for k in ("arm","intent","round_id")) and
            client["qualification"]["sha256"] == qualification_sha
            and client["inputs"]["sha256"] == gate.INPUT, "mismatched client and server plans")
    require(entry["arm"] == name and entry["intent"] == "matched"
            and type(entry["round_id"]) is int and entry["round_id"] == args.round_id
            and entry["qualification"]["sha256"] == qualification_sha, "pair intent, round or qualification")
    if name == "native-mtp1":
        require(not entry.get("candidate_installed") and not entry.get("plugin_sha256")
                and not (root/"workers").exists(), "candidate in control")
    else:
        require(entry["candidate_installed"] is True and entry["plugin_sha256"] == args.source_sha256
                and entry["public_sha256"] == document and entry["primed_rows"] == 256,
                "candidate code or document")
        terminal = read(root/"PROJECTION_ARM.json")
        require(terminal["complete"] is True and terminal["error"] is None, "candidate did not finish")
    return entry


def gains(control, trial):
    result = {}
    for key in ("output_tokens_per_second", "mean_ttft_ms", "mean_tpot_ms", "mean_e2e_s", "p95_e2e_s"):
        require(control[key] > 0 and trial[key] > 0, "invalid " + key)
        result[key] = (trial[key] / control[key] - 1) * 100
    return result


def audit(args):
    control, trial = gate.locate(args.native), gate.locate(args.candidate)
    require(control != trial and not (control/"client").samefile(trial/"client"), "same arm twice")
    prompts, reader = gate.freeze(args.inputs), gate.load_reader(args.tools)
    qsha, qualified = qualification(args.qualification.resolve(), args.source_sha256)
    document = gate.digest(prompts[gate.KEYS[0]][gate.BEGIN:gate.END])
    require(document == qualified["segment_sha256"], "different qualified document")
    a = plan(control, "native-mtp1", args, qsha, document)
    b = plan(trial, "hypic-projection", args, qsha, document)
    native, argv_a, metrics_a = gate.audit_arm(control, prompts, reader, True, plan=a)
    candidate, argv_b, metrics_b = gate.audit_arm(trial, prompts, reader, False, plan=b)
    require(argv_a == argv_b, "different server argv")
    first_a = min(v["submit_ns"] for v in native.values())
    first_b = min(v["submit_ns"] for v in candidate.values())
    require(max(v["done_ns"] for v in native.values()) <= first_b
            or max(v["done_ns"] for v in candidate.values()) <= first_a, "overlapping client windows")
    comparison = gate.compare(native, candidate)
    result = dict(round_id=args.round_id, first_arm="native-mtp1" if first_a < first_b else "hypic-projection",
                  qualification_sha256=qsha, source_sha256=args.source_sha256,
                  frozen_input_sha256=gate.INPUT, native=metrics_a, candidate=metrics_b,
                  delta_percent=gains(metrics_a, metrics_b), full_token_match=comparison["full_token_match"],
                  stream_matches=comparison["stream_matches"], first_difference=comparison["first_difference"],
                  per_value_verified_in_timing=False, valid_pair=False)
    try:
        scope = gate.coverage(trial/"workers", candidate, prompts, args.source_sha256, timed=True)
        result["hypic"] = scope
        require(scope["status"] == qualified["status"].replace("VERIFIED_", "OBSERVED_")
                and scope["measured_requests_hit"] > 0 and scope["skipped_measured_rows"] == 0
                and set(scope["measured_rows_per_module"]) == set(qualified["measured_rows_per_module"]),
                "missing or unqualified measured reuse")
    except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
        result["activation_error"] = str(exc)
    result["valid_pair"] = result["full_token_match"] and "activation_error" not in result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "candidate", "inputs", "tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--round-id", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = audit(args)
    except (OSError, KeyError, ValueError, TypeError, IndexError, AssertionError, ImportError) as exc:
        print(json.dumps(dict(valid_pair=False, error=str(exc)), separators=(",", ":")))
        return 1
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    return 0 if result["valid_pair"] else (2 if not result["full_token_match"] else 3)


if __name__ == "__main__":
    sys.exit(main())
