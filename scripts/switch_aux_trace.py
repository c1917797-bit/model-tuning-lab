"""Audit private visual and draft records for one offline joint planning case."""

import argparse
import hashlib
import json
from pathlib import Path

import switch_joint_evidence as evidence
import switch_speculation as spec
import switch_traffic
import switch_visual_tokens
from switch_trial import digest, require

SCHEMA = "switch-aux-trace/v1"
PIN = "auxiliary_trace_sha256"


def read(path):
    """JSON with no duplicate keys or non-finite numeric constants."""

    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate private record key")
        return obj

    def reject(_):
        raise ValueError("nonfinite private record")

    with Path(path).open("r", encoding="utf-8-sig") as src:
        data = json.load(src, object_pairs_hook=unique, parse_constant=reject)
    require(isinstance(data, dict), "expected a private record object")
    return data


def required(case):
    return PIN in case or "visual_processor_sha256" in case.get("model", {})


def check_config(case, trace, path):
    """Prevent config-only transitions from accepting different visual special IDs."""
    if path is None or trace is None or "visual" not in trace:
        return
    path = Path(path)
    raw = (path / "config.json" if path.is_dir() else path).read_bytes()
    require(
        len(raw) <= 4 * 1024**2
        and hashlib.sha256(raw).hexdigest() == case["model"]["config_sha256"],
        "visual target config drift",
    )
    root = json.loads(raw.decode("utf-8-sig"))
    text = root.get("text_config", root)
    ids = [
        {k: v for k, v in obj.items() if k.endswith(("_token_id", "_token_ids"))}
        for obj in (root, text)
    ]
    processor = trace["visual"]["processor"]
    require(
        digest(ids) == digest(processor["special_ids"])
        and type(text.get("vocab_size")) is int
        and text["vocab_size"] == processor["vocab_size"],
        "visual special IDs or vocabulary differ from target",
    )


def _references(case, trace, visual):
    references = trace["references"]
    require(
        isinstance(references, list) and len(references) == len(case["workloads"]),
        "missing auxiliary references",
    )
    pins = []
    mix = switch_traffic.distribution(case) if case.get("traffic") is not None else None
    for i, (w, refs) in enumerate(zip(case["workloads"], references)):
        width = w["batch"] if mix is None else mix[i]["concurrency"]
        pin = digest(refs)
        evidence.check_reference(refs, dict(batch=width), pin)
        if "vision" in w:
            require(
                visual[digest(w)] == [r["prompt_sha256"] for r in refs],
                "visual prompts differ from ordered references",
            )
        pins.append(pin)
    require(len(pins) == len(set(pins)), "repeated auxiliary references")
    return pins


def verify(case, trace, *, policy=None, before=None, preflight=False):
    """Return only public derived counts and a private set of consumed identities."""
    if trace is None:
        require(not required(case) and not preflight, "missing private auxiliary trace")
        return None, set()
    require(policy is None or policy.get("scope") == "offline", "auxiliary trace is offline only")
    require(case.get("scope") != "service", "auxiliary trace is offline only")
    spec.validate(case, policy=policy, before=before)
    visual = switch_visual_tokens.inspect(case) is not None
    draft = bool(case.get("speculation", {}).get("history"))
    require(visual or draft, "no visual or draft observations to audit")
    keys = {"schema", "target_sha256", "runtime_sha256", "references"}
    if visual:
        keys.add("visual")
    else:
        require("visual_processor_sha256" not in case["model"], "unused visual processor")
    if draft:
        keys.add("draft")
    require(
        isinstance(trace, dict) and set(trace) == keys and trace["schema"] == SCHEMA,
        "missing or unexpected auxiliary trace fields",
    )
    runtime = trace["runtime_sha256"]
    require(
        trace["target_sha256"] == spec.target_sha256(case)
        and evidence.identity(runtime)
        and runtime != digest(["unbound", case["hardware"]]),
        "different auxiliary target or runtime",
    )
    pin = digest(trace)
    require(
        (preflight and PIN not in case) or case.get(PIN) == pin, "private auxiliary trace drift"
    )
    result = dict(
        schema="switch-aux-audit/v1",
        auxiliary_trace_sha256=pin,
        scope="offline",
        runtime_sha256=runtime,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
    used = {pin}
    prompts = {}
    if visual:
        import switch_visual_trace

        report = switch_visual_trace.verify(case, trace["visual"])
        prompts = report.pop("prompts")
        result["visual"] = report
        used.add(report["trace_sha256"])
    refs = _references(case, trace, prompts)
    for binding in (case.get("speculation"), policy):
        if binding is not None:
            require(
                runtime == binding["runtime_sha256"] and refs == binding["references"],
                "auxiliary runtime or reference mismatch",
            )
    result["references"] = refs
    if draft:
        import switch_draft_trace

        vocab = trace["visual"]["processor"]["vocab_size"] if visual else None
        report = switch_draft_trace.verify(case, trace["draft"], vocab_size=vocab)
        batch = [report["trace_sha256"], *report.pop("sample_ids")]
        require(
            len(set(batch)) == len(batch) and used.isdisjoint(batch),
            "auxiliary evidence reused across roles",
        )
        used.update(batch)
        result["draft"] = report
    require(
        used.isdisjoint([runtime, *refs, *spec.evidence_ids(case)]),
        "auxiliary evidence reused across roles",
    )
    return result, used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--before")
    args = parser.parse_args()
    from switch_space import estimate

    case = read(args.case)
    require(estimate(case, case["baseline"])["feasible"], "infeasible baseline")
    report, _ = verify(case, read(args.trace), before=args.before, preflight=True)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
