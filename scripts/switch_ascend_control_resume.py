"""Resume the source pair from original, separately settled calibrations and one ceiling."""

import switch_ascend_control as control
import switch_ascend_control_run as runner
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


def assess(
    bundle,
    *,
    expected_bundle_sha256,
    limit_card_ns,
    results,
    result_pins,
    selection=None,
    selection_sha256=None,
):
    """Report unaccounted arms without starting them or treating missing receipts as release."""
    require(
        bound_sha(expected_bundle_sha256)
        and expected_bundle_sha256 == digest(bundle)
        and bundle["schema"] == "switch-ascend-control-bundle/v1"
        and bundle["action"] == "review_calibrations"
        and bundle["source_sha256"] == script_id("switch_ascend_control_bundle.py")
        and type(limit_card_ns) is int
        and limit_card_ns > 0
        and (selection is None) == (selection_sha256 is None)
        and results.keys() == result_pins.keys() <= set(control.pricing.ARMS),
        "need the pinned control bundle, budget and original receipt identities",
    )
    plan = bundle["plan"]
    contracts = bundle["contracts"]
    pins = bundle["contract_sha256"]
    require(
        control.pricing.marked(plan)
        and digest(plan) == bundle["plan_sha256"]
        and contracts.keys() == pins.keys() == set(control.pricing.ARMS)
        and digest(bundle["cohort"]) == bundle["cohort_sha256"]
        and bound_sha(bundle["layout_review_sha256"]),
        "changed source plan or missing controls",
    )
    profiles = plan["preflight"]["profiles"]
    coordinated_dp = profiles["new"].get("coordinated_dp", False)
    control.pick.check_mode(profiles["new"], coordinated_dp)
    control.review.require_framework(bundle["image"], profiles["new"], profiles["old"])
    control.review._image(bundle["image"], bundle["archive_sha256"])
    control.prep.check(plan, execution=True)
    records = {}
    missing = []
    for name in control.pricing.ARMS:
        contract = contracts[name]
        expected = {k: v for k, v in plan["arms"][name].items() if k != "stop_contract"}
        profile, cfg = control.prep._layout(profiles, name)
        require(
            digest(contract) == pins[name]
            and contract["name"] == name
            and contract["cohort_sha256"] == bundle["cohort_sha256"]
            and contract["arm"] == expected
            and expected["hardware_sha256"] == bundle["hardware_sha256"]
            and contract["config"] == cfg
            and contract.get("coordinated_dp", False)
            is (coordinated_dp and name == control.TREATMENT)
            and (
                profile["model"]["architecture"] != "qwen3_5"
                or (cfg["dp"] > 1) is (coordinated_dp and name == control.TREATMENT)
            )
            and contract["chunked_prefill"] is profile.get("chunked_prefill", True)
            and contract["patch_sha256"] is None
            and contract["case_sha256"] == digest(profiles["new"])
            and contract["old_sha256"] == digest(profiles["old"])
            and contract["image_sha256"] == digest(bundle["image"])
            and contract["archive_sha256"] == bundle["archive_sha256"]
            and contract["scripts"]
            == {k: script_id("switch_" + k + ".py") for k in control.calibration.SCRIPTS},
            "different calibration lineage",
        )
        if name not in results:
            missing.append(name)
            continue
        control.calibration.rates(
            results[name], expected_sha256=result_pins[name], expected_contract_sha256=pins[name]
        )
        records[name] = dict(contract_sha256=pins[name], result_sha256=result_pins[name])
    paid = control.calibration.check_allocations(results.values()) if results else 0
    subject = dict(
        plan_sha256=digest(plan), cohort_sha256=bundle["cohort_sha256"], captures=records
    )
    report = dict(
        schema="switch-ascend-control-resume/v1",
        bundle_sha256=expected_bundle_sha256,
        missing=missing,
        accounted=list(records),
        calibration_card_ns=paid,
        limit_card_ns=limit_card_ns,
        remaining_after_calibration_ns=max(0, limit_card_ns - paid),
        shortfall_ns=max(0, paid - limit_card_ns),
        device_requested=False,
        deployment_permitted=False,
        old_best_verified=False,
    )
    if missing:
        require(selection is None, "cannot approve a partial calibration pair")
        return dict(
            report, action="check_missing_receipts" if paid < limit_card_ns else "stop_budget"
        )
    if selection is None:
        return dict(
            report,
            action="review_captures" if paid < limit_card_ns else "stop_budget",
            subject=subject,
        )
    require(
        digest({k: v for k, v in selection.items() if k != "reviewer_sha256"}) == digest(subject),
        "different control review subject",
    )
    job = control.draft(
        plan,
        results=results,
        selection=selection,
        selection_sha256=selection_sha256,
        image=bundle["image"],
        archive_sha256=bundle["archive_sha256"],
    )
    needed = paid + job["estimated_card_ns"]
    report.update(shortfall_ns=max(0, needed - limit_card_ns), estimated_total_card_ns=needed)
    if needed > limit_card_ns:
        return dict(report, action="stop_budget")
    return dict(report, action="review_comparison", job=job, job_sha256=digest(job))


def run(
    source,
    target,
    folder,
    *,
    bundle,
    expected_bundle_sha256,
    limit_card_ns,
    results,
    result_pins,
    selection,
    selection_sha256,
    grant,
    grant_sha256,
    shared,
    approve,
    archive,
    timeout_s=300,
):
    """Honor both the remaining pair allowance and the independently issued run grant."""
    report = assess(
        bundle,
        expected_bundle_sha256=expected_bundle_sha256,
        limit_card_ns=limit_card_ns,
        results=results,
        result_pins=result_pins,
        selection=selection,
        selection_sha256=selection_sha256,
    )
    require(
        report["action"] == "review_comparison"
        and digest(grant) == grant_sha256
        and grant["review_sha256"] == report["job_sha256"]
        and report["job"]["estimated_card_ns"]
        <= grant["limit_ns"]
        <= report["remaining_after_calibration_ns"],
        "source comparison not covered by the remaining allowance and grant",
    )
    profiles = bundle["plan"]["preflight"]["profiles"]
    old = {
        k: v
        for k, v in profiles["new"].items()
        if k not in ("control_study", "checkpoints", "coordinated_dp")
    }
    return runner.run(
        source,
        target,
        folder,
        shared=shared,
        grant=grant,
        grant_sha256=grant_sha256,
        approve=approve,
        archive=archive,
        archive_sha256=bundle["archive_sha256"],
        release=bundle["image"]["versions"]["vllm_ascend"],
        case=profiles["old"],
        old=old,
        coordinated_dp=profiles["new"].get("coordinated_dp", False),
        config=profiles["configs"][control.TREATMENT],
        results=results,
        selection=selection,
        selection_sha256=selection_sha256,
        auxiliary_layouts=bundle["auxiliary_layouts"],
        timeout_s=timeout_s,
    )
