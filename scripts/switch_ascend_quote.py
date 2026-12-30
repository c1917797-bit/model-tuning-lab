"""Reprice one exact Ascend treatment from original paid benchmark records, offline only."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from switch_ascend_incumbent import verify_incumbent
import switch_ascend_references as references
import switch_ascend_review as review
import switch_large_evidence as large
import switch_rewrite_cost as cost
import switch_rewrite_history as history
import switch_rewrite_preflight as prep
import switch_rewrite_timing as timing
import switch_rewrite_usage as usage
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

WIDTHS = review.dataset.WIDTHS
ARMS = tuple(prep.ROLES)
NS = 10**9


def cold_start(*, catalog=None, cohort=None, capture=None, expected_sha256=None):
    """Report what an independent native screening run can and cannot price."""
    seen = []
    if any(v is not None for v in (catalog, cohort, capture, expected_sha256)):
        require(
            all(v is not None for v in (catalog, cohort, capture, expected_sha256)),
            "need complete original reference evidence",
        )
        references.bind(catalog, cohort, capture, expected_sha256=expected_sha256)
        seen = sorted({len(group) for group in capture["contract"]["slots"]})
    return dict(
        status="need_independent_prices",
        reference_widths=seen,
        reference_sha256=expected_sha256,
        missing_rates={name: list(WIDTHS) for name in ARMS},
        missing_evidence=[
            "independent_old_best_selection",
            "per_arm_batch_clocks",
            "phase_token_counts",
            "activation_release_clocks",
            "screen_rates_and_setup",
            "independent_reprofile_budget",
            "remaining_card_and_wall_time",
        ],
        device_requested=False,
        deployment_permitted=False,
    )


def _floor(tokens, elapsed):
    require(tokens > 0 and elapsed > 0, "missing independent phase tokens or time")
    rate = tokens * NS // elapsed
    require(rate > 0, "below integer rate resolution")
    return rate


def _fit(groups, mtp):
    # Use primary measured groups only. Charge the entire mixed window to
    # both paths, never count TP copies as additional processed tokens.
    speeds = dict(prefill_tps=[], decode_tps=[], draft_tps=[])
    for group in groups:
        data = timing.analyze(group)
        require(data["status"] == "complete", "missing rank intervals")
        phases = data["phases"]
        p, d, m = (phases[k] for k in ("prefill", "decode", "mixed"))
        inputs = sum(r["input_tokens"] for r in group["requests"])
        outputs = sum(r["tokens"] - 1 for r in group["requests"])
        drafts = sum(r["draft_tokens"] for r in phases.values())
        mixed = m["exposure_upper_ns"]
        require(
            inputs == p["prefill_tokens"] + m["prefill_tokens"]
            and sum(r["committed_tokens"] for r in phases.values())
            == outputs + len(group["requests"]),
            "rank token count drift",
        )
        speeds["prefill_tps"].append(_floor(inputs, p["exposure_upper_ns"] + mixed))
        if outputs:
            speeds["decode_tps"].append(_floor(outputs, d["exposure_upper_ns"] + mixed))
        if drafts:
            require(mtp > 0, "unexpected draft work")
            # No isolated draft timer. Price proposals against the entire
            # active interval, including verification and overlap.
            speeds["draft_tps"].append(_floor(drafts, data["active_union_ns"]))
    require(
        speeds["prefill_tps"] and speeds["decode_tps"] and (not mtp or speeds["draft_tps"]),
        "insufficient measured phase coverage",
    )
    return {k: min(v) if v else 0 for k, v in speeds.items()}


def _cell(width, samples, mtp):
    groups = (g for primary, arm, _, _ in samples if primary for g in arm["groups"])
    rates = _fit(groups, mtp)
    startup = release = overhead = 0
    for _, arm, start, end in samples:
        previous = None
        for group in arm["groups"]:
            begin = group["start_ns"]
            rows = group["requests"]
            finish = max(r["end_ns"] for r in rows)
            if previous is None:
                startup = max(startup, begin - start)
                previous = begin
            inputs = sum(r["input_tokens"] for r in rows)
            outputs = sum(r["tokens"] for r in rows)
            # Charge residual wall time including inter-group gaps, even
            # on warmups and padding. No rates are fitted on those groups.
            booked = cost._duration(inputs, rates["prefill_tps"]) + cost._duration(
                outputs, rates["decode_tps"]
            )
            active = timing.analyze(group)["active_union_ns"]
            overhead = max(overhead, finish - previous - min(booked, active))
            previous = finish
        release = max(release, end - previous)
    row = dict(batch=width, startup_ns=startup, release_ns=release, group_ns=overhead, **rates)
    cost._rate(row, width, mtp)
    return row


def estimate_batch(groups, *, batch, startup_ns, release_ns, mtp):
    """Price a previously verified, continuously timed activation of one width.

    The producer must check rank, request, model, clock, activation and release
    identity. This arithmetic does not grant authority or establish performance.
    """
    require(
        type(batch) is int
        and batch in WIDTHS
        and type(groups) in (tuple, list)
        and groups
        and all(cost._integer(t) for t in (startup_ns, release_ns, mtp)),
        "invalid calibration width, lifecycle or draft settings",
    )
    previous = 0
    for group in groups:
        rows = group["requests"]
        require(
            cost._integer(group["start_ns"])
            and group["start_ns"] >= previous
            and len(rows) == batch
            and all(
                cost._integer(row["input_tokens"], 1)
                and cost._integer(row["tokens"], 1)
                and cost._integer(row["end_ns"], 1)
                and row["end_ns"] > group["start_ns"]
                for row in rows
            ),
            "invalid calibration clocks, width or token counts",
        )
        previous = max(row["end_ns"] for row in rows)
    sample = (True, dict(groups=groups), groups[0]["start_ns"] - startup_ns, previous + release_ns)
    return _cell(batch, [sample], mtp)


def _rates(plan, receipts, ledger):
    cells = {name: {b: [] for b in WIDTHS} for name in ARMS}
    records = iter(usage._arms(receipts))
    for lease in ledger["leases"]:
        cursor = lease["start_ns"]
        stamps = lease["activations"]
        for i, stamp in enumerate(stamps):
            section, width, n, arm = next(records)
            name = arm["name"]
            require(
                stamp["sample_sha256"] == arm["sample_sha256"]
                and lease["devices"] == plan["arms"][name]["devices"],
                "different activation or spare-card allocation",
            )
            end = lease["end_ns"] if i + 1 == len(stamps) else stamp["end_ns"]
            cells[name][width].append((section % 2 == 0 and n >= plan["warmups"], arm, cursor, end))
            cursor = end
    require(next(records, None) is None, "missing paid activation")
    return {
        name: [
            _cell(width, items, prep._layout(plan["preflight"]["profiles"], name)[1]["mtp"])
            for width, items in cells[name].items()
        ]
        for name in ARMS
    }


def _replay(plan, doc):
    receipts, account = doc["receipts"], doc["accounting"]
    require(
        doc["schema"] == large.SCHEMA
        and len(receipts) == 4
        and digest(doc["arms"]) == digest(plan["arms"])
        and digest(doc["profiles"]) == digest(plan["preflight"]["profiles"]),
        "need four original sections and matching plan",
    )
    large.verify_replicas(plan, doc)
    report, obs = history.observe(
        plan, *receipts[2:], prior=receipts[0], prior_coverage=receipts[1], accounting=account
    )
    require(
        report["valid_outputs"] and all(r["stable"] for r in obs["batches"]),
        "unusable benchmark output or unstable run",
    )
    rates = _rates(plan, receipts, account["ledger"])
    price = deepcopy(account["price"])
    for name in ARMS:
        price["arms"][name]["batches"] = rates[name]
    cost.estimate(plan, price)
    return rates, obs


def _match(plan, draft):
    profiles = plan["preflight"]["profiles"]
    require(
        plan["warmups"] == 1
        and plan["repeats"] == 3
        and plan["max_tokens"] == profiles["new"].get("max_tokens", 512),
        "different fixed benchmark protocol",
    )
    for name, role in prep.ROLES.items():
        spec = plan["arms"][name]
        quote = draft["candidates"][0] if name == "new_optimized" else draft[name]
        profile = profiles[role]
        case, cfg = prep._layout(profiles, name)
        if name != "new_optimized":
            require(
                digest(cfg) == digest(profile["baseline"])
                and case.get("chunked_prefill", True) == profile.get("chunked_prefill", True),
                "different control settings",
            )
        side = prep.SIDES[role]
        checkpoint = profiles["new"]["checkpoints"][side]
        require(
            quote["runtime_sha256"] == spec["runtime_sha256"]
            and spec["hardware_sha256"] == draft["hardware_sha256"]
            and checkpoint["manifest_sha256"] == digest(plan["preflight"]["manifests"][side])
            and checkpoint["weights_sha256"] == spec["model_sha256"]
            and checkpoint["tokenizer_bundle_sha256"] == spec["tokenizer_sha256"],
            "different runtime, hardware or checkpoint",
        )


def prepare(
    plan,
    doc,
    *,
    selection,
    selection_sha256,
    old_original,
    catalog,
    image,
    archive_sha256,
    hardware_sha256,
    patch_sha256=None,
):
    """An independently retained selection binds both the historical run and incumbent file."""
    require(
        plan.get("scope") == "offline_engine"
        and plan["preflight"]["engine_inputs_checked"] is True,
        "only actual engine plans can be priced",
    )
    require(
        bound_sha(selection_sha256)
        and digest(selection) == selection_sha256
        and selection.keys()
        == {
            "schema",
            "plan_sha256",
            "evidence_sha256",
            "reviewer_sha256",
            "old_best_evidence_sha256",
        }
        and selection["schema"] == "switch-ascend-quote-selection/v1"
        and bound_sha(selection["reviewer_sha256"])
        and selection["plan_sha256"] == digest(plan)
        and selection["evidence_sha256"] == digest(doc),
        "different or missing independent historical selection",
    )
    incumbent = selection["old_best_evidence_sha256"]
    profiles = plan["preflight"]["profiles"]
    review.require_framework(image, profiles["new"], profiles["old"])
    verify_incumbent(
        old_original,
        expected_sha256=incumbent,
        case=profiles["new"],
        old=profiles["old"],
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=hardware_sha256,
    )
    rates, obs = _replay(plan, doc)
    if profiles["old"].get("coordinated_dp"):
        # Replay checked the complete sections and their shared grant.
        # The independent selection must name that same source comparison.
        first = next(e for e in doc["replica_activations"][0] if e["name"] == "old_best")
        require(
            first["replica_binding"]["request"]["old_best_sha256"] == incumbent,
            "different historical replica incumbent",
        )
    quotes = dict(
        old_best=rates["old_best"],
        new_native=rates["new_native"],
        candidates=[
            dict(config=profiles["configs"]["new_optimized"], batches=rates["new_optimized"])
        ],
    )
    draft = review._draft(
        profiles["new"],
        catalog,
        old=profiles["old"],
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=hardware_sha256,
        old_best_evidence_sha256=incumbent,
        quotes=quotes,
        patch_sha256=patch_sha256,
    )
    _match(plan, draft)
    return dict(
        status="draft",
        review=draft,
        draft_sha256=digest(draft),
        source_observation_sha256=digest(obs),
        selection_sha256=selection_sha256,
        pricing_script_sha256=script_id("switch_ascend_quote.py"),
        incumbent_script_sha256=script_id("switch_ascend_incumbent.py"),
        device_requested=False,
        quality_evidence=False,
        deployment_permitted=False,
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--gaps", action="store_true", help="list missing independent cold-start inputs"
    )
    for key in ("plan", "evidence", "catalog", "image", "selection", "old-original", "out"):
        cli.add_argument("--" + key, type=Path)
    for key in ("archive", "hardware", "selection", "patch"):
        cli.add_argument("--" + key + "-sha256")
    a = cli.parse_args(argv)
    if a.gaps:
        require(not any(v for k, v in vars(a).items() if k != "gaps"), "gaps check takes no files")
        print(json.dumps(cold_start(), sort_keys=True))
        return 3
    if not all(v for k, v in vars(a).items() if k not in ("gaps", "patch_sha256")):
        cli.error(
            "need plan, evidence, selection and pin, old original, catalog, image, archive and hardware pins and output"
        )
    from switch_ascend_screen_source import _output

    out = _output(a.out)
    result = prepare(
        review._read(a.plan),
        review._read(a.evidence),
        catalog=review._read(a.catalog),
        selection=review._read(a.selection),
        selection_sha256=a.selection_sha256,
        old_original=a.old_original,
        image=review._read(a.image),
        archive_sha256=a.archive_sha256,
        hardware_sha256=a.hardware_sha256,
        patch_sha256=a.patch_sha256,
    )
    body = result.pop("review")
    with os.fdopen(os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(json.dumps(body, sort_keys=True, allow_nan=False).encode())
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
