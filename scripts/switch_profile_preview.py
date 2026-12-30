"""Preview four independent prompt lengths with both tokenizers and no model inference."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import switch_ascend_profile_batch as batch
import switch_ascend_screen_check as check
import switch_ascend_screen_source as screen
from switch_trial import digest, require


def _layouts(case, treatments):
    # Compare one cold, constant-card representative per candidate DP degree.
    # This is a feasibility preview. Handoff uses every actually priced contract.
    native = case["baseline"]
    require(native["dp"] == 1 and native["pp"] == 1, "need a single native control")
    chunks = case.get("chunked_prefill", True)
    choices = {}
    for cfg in treatments:
        if (
            cfg["pp"] == 1
            and not cfg["mtp"]
            and not cfg["prefix_cache"]
            and cfg["tp"] * cfg["dp"] == native["tp"]
        ):
            choices.setdefault(cfg["dp"], cfg)
    require(
        choices and not native["prefix_cache"] and not native["mtp"],
        "no eligible cold diagnostic pair",
    )
    return [
        dict(c, chunked_prefill=c.get("chunked_prefill", chunks))
        for c in [native, *(choices[k] for k in sorted(choices, reverse=True))]
    ]


def preview(source, target, draft, paths, lengths=None):
    """Check inputs before a price or grant exists. No text, IDs or answers in output."""
    require(Path(source).resolve() != Path(target).resolve(), "need distinct model roots")
    case = deepcopy(draft["case"])
    require(
        draft["action"] == "review_inputs"
        and digest(case) == draft["case_sha256"]
        and not case.get("traffic")
        and [w["batch"] for w in case["workloads"]] == list(batch.WIDTHS)
        and not set(case).intersection({"price", batch.PIN, batch.PROMPTS}),
        "need the original unpriced four-group draft",
    )
    if lengths is not None:
        require(
            len(lengths) == len(batch.WIDTHS) and all(type(n) is int and n >= 2 for n in lengths),
            "need four complete lengths",
        )
        for w, n in zip(case["workloads"], lengths):
            w["input_tokens"] = n
    configs = _layouts(case, draft["treatments"])
    cohort = screen.build(target, paths, case=case)
    caps = [w["output_tokens"] for w in case["workloads"]]
    groups = {}
    for side, root, profile in (("source", source, draft["old"]), ("target", target, case)):
        slots = deepcopy(cohort["slots"])
        check.encode(
            root, profile, case["checkpoints"][side], side, cohort, slots, profile["baseline"], caps
        )
        groups[side] = slots
    selected = batch.plan(case, groups["target"], configs)
    matches = [
        sum(a["input_ids_sha256"] == b["input_ids_sha256"] for a, b in zip(left, right))
        for left, right in zip(groups["source"], groups["target"])
    ]
    return dict(
        schema="switch-ascend-profile-preview/v1",
        draft_sha256=digest(draft),
        workload_changed=digest(case) != draft["case_sha256"],
        lengths=[w["input_tokens"] for w in case["workloads"]],
        selected_lengths=[s["input_tokens"] for s in selected["selected"]],
        counts=selected["counts"],
        layouts=selected["layouts"],
        missing_groups=selected["missing_groups"],
        total_variation=selected["total_variation"],
        screen_widths=list(batch.WIDTHS),
        matching_sequences=matches,
        screen_source=cohort["screen_source"],
        profile_batch_sha256=digest(selected),
        profile_prompts_sha256=digest(batch.manifest(selected)),
        profile_slots_sha256=selected["cohort_sha256"],
        device_requested=False,
        timing_measured=False,
        quality_evidence=False,
        deployment_permitted=False,
        approved=False,
        action="review_inputs",
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "target", "draft", *screen.PINS):
        cli.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    cli.add_argument("--lengths", nargs=4, type=int)
    args = cli.parse_args(argv)
    draft = json.loads(
        screen.local._input(args.draft).read_bytes(), object_pairs_hook=screen.fixed._unique
    )
    report = preview(
        args.source, args.target, draft, {k: getattr(args, k) for k in screen.PINS}, args.lengths
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
