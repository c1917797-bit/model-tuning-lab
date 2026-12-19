"""Forensics for a closed Q32 shadow. Never issue or alter a correctness verdict."""
import argparse
import json
from pathlib import Path

import audit_observe as observed
import free21 as shadow
import sched21
from q64_audit import check, digest, read

PINS = {
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
    "vllm/vllm/sampling_params.py": "f21efc98bf8ce8aab88eb67adb4207285e509a167d976e14d3e2e8282e024bea",
    "vllm/vllm/v1/sample/logits_processor/builtin.py":
        "6105816ece77e5b1dbee0d07abc90ce039d650bac2ddb85c93280c48b00f2ebe",
    "vllm-ascend/vllm_ascend/sample/rejection_sampler.py":
        "bb1d39de851540c16c2dd2b16df60c60a1fc4957cedb88bdce9417efc0d55eda",
}


def classify(choice, first, second, gap, stops, emitted, lower, role, drafts):
    if choice == first or (choice == second and gap == 0):
        return "raw"
    if (choice == second and gap > 0 and first in stops and second not in stops and
            0 <= emitted < lower and role == "rejected" and drafts == 1):
        return "consistent_with_min_tokens"
    return "unexplained"


def inspect(helpers, owner, workspace, report):
    ctx, a = shadow.setup(helpers)
    doc = shadow.audit(ctx, a, owner)
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
    check((encoded+"\n").encode() == report.read_bytes() and
          doc["native_return_only"] and not doc["numerical_gate_passed"],
          "raw diagnostic changed")
    root = owner/"Bobs"
    plan = read(root/"ENTRY_PLAN.json")
    argv = plan["argv"]
    model, = [Path(arg) for arg in argv if isinstance(arg, str) and arg.endswith("/model")]
    for name, pin in PINS.items():
        check(digest((model if name == "generation_config.json" else workspace)/name) == pin, name)
    stop_ids = read(model/"generation_config.json")["eos_token_id"]
    stops = {observed.token_hash([v]) for v in stop_ids}
    b = sched21.bind_shadow(ctx, owner, doc)
    frames = [json.loads(line) for line in (root/"q38_observe/sample-0.jsonl").read_bytes().splitlines()[1:]]
    delta = []
    for key, case, events in zip(observed.fc.KEYS, b["rows"], b["events"]):
        request = read(root/"client"/key/"request.json")
        check(request["min_tokens"] == request["max_tokens"] == 512 and
              request["ignore_eos"] is True and request["temperature"] == 0 and
              len(events) == len(case["ids"]) == 512, "request policy or coverage")
        for j, event in enumerate(events):
            f = frames[event.step-1]
            k = sum(1+r[3] for r in f["rows"][:event.slot]) + int(event.role == "bonus")
            first, second, margin = f["ranking"][k]
            target = observed.token_hash(case["ids"][j:j+1])
            reason = classify(target, first, second, margin, stops, j, request["min_tokens"],
                              event.role, f["rows"][event.slot][3])
            if reason != "raw":
                mismatch = doc["comparison"]["differences"].get(key, {}).get("first_difference")
                delta.append(dict(key=key, output=j+1, step=event.step, gap=margin,
                                  first_is_configured_eos=first in stops, emitted_second=target == second,
                                  role=event.role, at_first_mismatch=(mismatch == j+1), reason=reason))
    check(len(delta) == doc["scores"]["pre_sample_token_rank"].get("other", 0), "raw gap count")
    keys = [observed.token_hash(p) for p in ctx.prompts[2:]]
    geometry = sched21.analyze(a, b, keys, True)
    check(geometry["measured_exact"] == doc["comparison"]["measured_exact"], "first differences")
    return dict(raw_sampler_coverage_passed=doc["raw_sampler_coverage_passed"],
                raw_sampler_counts=doc["scores"]["pre_sample_token_rank"], policy_evidence=PINS,
                exceptions=delta, post_processor_logits_observed=False, strictly_diagnostic=True,
                raw_report_sha=digest(report), geometry=geometry, same_schedule_certified=False,
                numerical_gate_passed=False, formal_performance=False,
                limitation="Raw top two only. Consistency with EOS masking is not a trace of post-mask logits.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("helpers", "owner", "workspace", "report"):
        p.add_argument(name, type=Path)
    result = inspect(*(v.resolve(strict=True) for v in vars(p.parse_args()).values()))
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
    if not result["raw_sampler_coverage_passed"]:
        raise SystemExit(2)
