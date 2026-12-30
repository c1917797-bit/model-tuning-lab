"""Move a settled source comparison into a bounded, independently priced model switch."""

from copy import deepcopy
from itertools import zip_longest
from pathlib import Path

import switch_ascend_calibration as calibration
import switch_ascend_control_bundle as bundle_api
import switch_ascend_control_resume as resume
import switch_ascend_incumbent as incumbent
import switch_ascend_profile_batch as batch
import switch_concurrent_plan as service_plan
from switch_ascend_lease import _check, _clock
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SCHEMA = "switch-ascend-handoff/v1"


def _proof(old, original, pin):
    if old.get("coordinated_dp") is True:
        return dict(coordinated_dp=True, old_original=original, old_best_evidence_sha256=pin)
    return {}


def _shortlist(packet, screens, enabled):
    ordinary = screens["target"]["candidates"]
    require("target_replicas" not in packet["case"], "need an unmodified onboarding case")
    if not enabled:
        return ordinary
    replicas = screens["target_replicas"]
    case = dict(packet["case"], target_replicas=True)
    choices, compatible = bundle_api.onboard.replica_choices(case, replicas, ordinary)
    accepted = choices["candidates"]
    require(replicas["selected"] and accepted, "no eligible target replica layout")
    packet["case"] = case
    packet["replica_choices"] = choices
    # Alternate the two frontiers without changing order within either one.
    return [r for pair in zip_longest(accepted, compatible) for r in pair if r is not None]


def _launch_mode(packet, name, cfg, original):
    if name == "old_best":
        return _proof(packet["old"], original, packet["old_best_evidence_sha256"])
    if name == "new_optimized" and packet.get("patch_sha256") is not None:
        require(
            cfg["dp"] == cfg["pp"] == 1
            and cfg["tp"] > 1
            and not any(cfg[k] for k in ("mtp", "graph", "prefix_cache")),
            "unsupported patch probe layout",
        )
        return dict(patch_sha256=packet["patch_sha256"])
    if name == "new_optimized" and packet["case"].get("target_replicas") and cfg["dp"] > 1:
        return dict(coordinated_dp=True)
    return {}


def _source(draft, state, original, pin):
    """Deduct the two original short runs and both formal sections exactly once."""
    check = resume.assess(**state)
    bundle = state["bundle"]
    require(
        check["action"] == "review_comparison" and bundle["draft_sha256"] == digest(draft),
        "need the independently priced source job for this draft",
    )
    plan, doc = incumbent._read(original, pin)
    grant = doc["grant"]
    require(
        digest(plan) == bundle["plan_sha256"]
        and grant["review_sha256"] == check["job_sha256"]
        and grant["limit_ns"] <= check["remaining_after_calibration_ns"],
        "wrong source job or allowance",
    )
    bindings = {k: bundle[k] for k in ("image", "archive_sha256", "hardware_sha256")}
    choice = incumbent._select(
        plan, doc, expected_sha256=pin, case=draft["case"], old=draft["old"], **bindings
    )
    samples = list(state["results"].values())
    clock = doc["settlement"]["clock_sha256"]
    paid = calibration.check_allocations(samples, grant=grant, clock_sha256=clock)
    leases = doc["accounting"]["ledger"]["leases"]
    require(
        paid == check["calibration_card_ns"]
        and max(r["lease"]["end_ns"] for r in samples) <= leases[0]["start_ns"],
        "overlapping or differently charged source measurements",
    )
    spent = doc["settlement"]["settled_card_ns"]
    return dict(
        schema=SCHEMA,
        **deepcopy(bindings),
        source_sha256=script_id("switch_ascend_handoff.py"),
        source_bundle_sha256=state["expected_bundle_sha256"],
        old_best_evidence_sha256=pin,
        old=choice["old"],
        case=deepcopy(draft["case"]),
        selected_arm=choice["selected_arm"],
        source_observation_sha256=choice["source_observation_sha256"],
        resources=deepcopy(grant["resources"]),
        clock_sha256=clock,
        source_end_ns=leases[-1]["end_ns"],
        allocations=[
            grant["allocation_sha256"],
            *sorted(r["grant"]["allocation_sha256"] for r in samples),
        ],
        source_calibration_card_ns=paid,
        source_comparison_card_ns=spent,
        limit_card_ns=state["limit_card_ns"],
        remaining_card_ns=state["limit_card_ns"] - paid - spent,
        device_requested=False,
        deployment_permitted=False,
        quality_evidence=False,
    )


def prepare(
    source,
    target,
    *,
    draft,
    paths,
    control_state,
    old_original,
    old_best_evidence_sha256,
    max_candidates=1,
    timeout_s=120,
    target_replicas=False,
    concurrent=None,
    patch_sha256=None,
):
    """Rebuild the target cohort. Never carry the source study's tokens or timings forward."""
    require(type(max_candidates) is int and 1 <= max_candidates <= 129, "invalid candidate budget")
    require(type(target_replicas) is bool, "ambiguous target replica switch")
    packet = _source(draft, control_state, old_original, old_best_evidence_sha256)
    if patch_sha256 is not None:
        require(
            bound_sha(patch_sha256)
            and not target_replicas
            and packet["image"]["versions"]["vllm_ascend"] == "0.30.0"
            and packet["case"]["model"]["dtype"] == "BF16",
            "unsupported patch handoff",
        )
        packet["patch_sha256"] = patch_sha256
    if packet["remaining_card_ns"] <= 0:
        return dict(packet, action="stop_budget")
    roots = dict(source=Path(source).absolute(), target=Path(target).absolute())
    bundle = control_state["bundle"]
    manifests = draft["auxiliary_reference"]["manifests"]
    bundle_api.auxiliary._inputs(roots, draft, manifests)
    before = bundle_api.onboard._snapshot(roots)
    screens = bundle_api._screen(roots, draft, manifests, target_replicas=target_replicas)
    choices = screens["target"]
    require(
        choices == bundle["choices"]["target"]
        and (choices["selected"] is not None or target_replicas),
        "different or unavailable target layouts",
    )
    candidates = _shortlist(packet, screens, target_replicas)
    if concurrent is not None:
        require(
            type(concurrent) is dict
            and concurrent.keys() - {"supervisor"}
            == {"rootfs", "session_s", "cleanup_s", "timeout_s"},
            "need an extracted service image and independent time limits",
        )
        packet["case"] = service_plan.prepare(
            **roots,
            case=packet["case"],
            old=packet["old"],
            candidates=[row["config"] for row in candidates],
            image=packet["image"],
            frontend=service_plan.sources.inventory(concurrent["rootfs"]),
            manifests=manifests,
            supervisor=concurrent.get("supervisor", "builtin"),
            patch_sha256=patch_sha256,
            **{k: concurrent[k] for k in ("session_s", "cleanup_s", "timeout_s")},
        )
        packet["service_planner_sha256"] = script_id("switch_concurrent_plan.py")
    elif "concurrent_validation" in packet["case"]:
        service_plan.check_supervisor(
            packet["case"]["concurrent_validation"],
            [
                packet["old"]["baseline"],
                packet["case"]["baseline"],
                *(r["config"] for r in candidates),
            ],
        )
    cohort = bundle_api.onboard.screen.build(roots["target"], paths, case=packet["case"])
    require(
        digest(cohort["case"]) == cohort["case_sha256"] == digest(packet["case"]),
        "different target cohort",
    )
    contract_args = dict(
        image=packet["image"],
        archive_sha256=packet["archive_sha256"],
        hardware_sha256=packet["hardware_sha256"],
        expected_cohort_sha256=digest(cohort),
        old=packet["old"],
        timeout_s=timeout_s,
    )

    def contract(name, config=None):
        source_arm = name == "old_best"
        side = "source" if source_arm else "target"
        extra = _launch_mode(packet, name, config, old_original)
        return calibration._contract(
            roots[side],
            cohort,
            name=name,
            config=config,
            inventory=manifests[side],
            **contract_args,
            **extra,
        )

    native = contract("new_native")
    old = contract("old_best")
    case = packet["case"]
    candidates, deferred = batch.shortlist(
        case, native, candidates, min(max_candidates, case["max_candidates"])
    )
    require(candidates, "no common profile batch across eligible target layouts")
    if deferred:
        packet["profile_deferred"] = deferred
    if case["model"]["architecture"] == "qwen3_5":
        bundle_api.onboard.pair.search.reviewed_space(
            case, [digest(entry["config"]) for entry in candidates]
        )
    priced = [contract("new_optimized", entry["config"]) for entry in candidates]
    contracts = [native, *priced, old]
    _service(packet, contracts)
    require(
        all(
            c["capacity"]["feasible"] is True and c["arm"]["devices"] == len(packet["resources"])
            for c in contracts
        )
        and all(
            c["slots"] == native["slots"] and c["stop_ids"] == native["stop_ids"] for c in priced
        )
        and before == bundle_api.onboard._snapshot(roots),
        "infeasible, unpaired or changed calibration inputs",
    )
    return dict(
        packet,
        action="review_calibrations",
        profile_plan=batch.from_contracts(packet["case"], contracts),
        cohort=cohort,
        cohort_sha256=digest(cohort),
        contracts=contracts,
        contract_sha256=list(map(digest, contracts)),
        pending=[
            "calibration_approvals",
            "fresh_grants",
            "metered_calibrations",
            "dispatch_review",
        ],
    )


def _service(packet, contracts):
    settings = packet["case"].get("concurrent_validation", {})
    require(
        (not settings or settings.get("patch_sha256") == packet.get("patch_sha256"))
        and all(
            c.get("patch_sha256")
            == (packet.get("patch_sha256") if c["name"] == "new_optimized" else None)
            for c in contracts
        ),
        "different service or calibration patch",
    )
    mode = service_plan.check_supervisor(settings, (c["config"] for c in contracts))
    if "service_planner_sha256" not in packet:
        return
    require(
        mode is not None
        and packet["service_planner_sha256"] == script_id("switch_concurrent_plan.py")
        and all(
            digest(c["stop_ids"])
            == digest(settings["stop_ids"]["old" if c["name"] == "old_best" else "new"])
            for c in contracts
        ),
        "service generation policy or planner differs from calibration",
    )
    for c in contracts[1:-1]:
        service_plan.resolve(settings["aliases"], c["config"]["max_model_len"])


def _check_roles(packet):
    """Rejoin every calibration to the exact target clock and the fixed incumbent."""
    case, old, cohort = packet["case"], packet["old"], packet["cohort"]
    calibration.review.screen_roles(case, old)
    target, source = digest(case), digest(old)
    contracts = packet["contracts"]
    _service(packet, contracts)
    require(
        target == cohort["case_sha256"] == digest(cohort["case"])
        and digest(cohort) == packet["cohort_sha256"]
        and len(contracts) >= 3
        and contracts[0]["name"] == "new_native"
        and contracts[-1]["name"] == "old_best"
        and all(c["name"] == "new_optimized" for c in contracts[1:-1])
        and list(map(digest, contracts)) == packet["contract_sha256"]
        and all(
            c["case_sha256"] == target
            and c["old_sha256"] == source
            and c["cohort_sha256"] == packet["cohort_sha256"]
            and c["checkpoint"]
            == case["checkpoints"]["source" if c["name"] == "old_best" else "target"]
            for c in contracts
        ),
        "changed handoff cohort, profiles or calibration contracts",
    )


def launch_args(packet, contract, old_original):
    """The same arguments must reconstruct each reviewed contract at launch."""
    _check_roles(packet)
    require(digest(contract) in packet["contract_sha256"], "foreign calibration contract")
    source = contract["name"] == "old_best"
    extra = _launch_mode(packet, contract["name"], contract["config"], old_original)
    require(
        contract["coordinated_dp"] is extra.get("coordinated_dp", False), "changed launcher mode"
    )
    return ("source" if source else "target"), dict(
        name=contract["name"],
        old=packet["old"],
        config=contract["source_config"],
        archive_sha256=packet["archive_sha256"],
        expected_cohort_sha256=packet["cohort_sha256"],
        timeout_s=contract["timeout_s"],
        **extra,
    )


def assess(packet, *, expected_sha256, results, result_pins):
    """Check a contiguous receipt prefix. A missing result is never a release certificate."""
    require(
        bound_sha(expected_sha256)
        and digest(packet) == expected_sha256
        and packet["schema"] == SCHEMA
        and packet["action"] == "review_calibrations"
        and packet["source_sha256"] == script_id("switch_ascend_handoff.py")
        and packet["remaining_card_ns"]
        == packet["limit_card_ns"]
        - packet["source_calibration_card_ns"]
        - packet["source_comparison_card_ns"]
        and digest(packet["profile_plan"])
        == digest(batch.from_contracts(packet["case"], packet["contracts"]))
        and len(results) == len(result_pins) <= len(packet["contracts"]),
        "changed handoff, amount or result count",
    )
    _check_roles(packet)
    end = packet["source_end_ns"]
    captures = []
    for row, pin, expected in zip(results, result_pins, packet["contract_sha256"]):
        require(
            digest(row["contract"]) == expected
            and digest(row) == pin
            and row["grant"]["allocation_sha256"] not in packet["allocations"]
            and row["grant"]["resources"] == packet["resources"]
            and row["grant"]["hardware_sha256"] == packet["hardware_sha256"]
            and end <= row["lease"]["start_ns"],
            "foreign, reused or overlapping capture",
        )
        calibration.rates(row, expected_sha256=pin, expected_contract_sha256=expected)
        if "patch_state" in row:
            _patch_cost(packet, results[: len(captures)], row["patch_state"])
        captures.append(dict(contract_sha256=expected, result_sha256=pin))
        end = row["lease"]["end_ns"]
    paid = (
        calibration.check_allocations(results, clock_sha256=packet["clock_sha256"])
        if results
        else 0
    )
    remaining = packet["remaining_card_ns"] - paid
    status = dict(
        calibration_card_ns=paid,
        remaining_card_ns=max(remaining, 0),
        overrun_card_ns=max(-remaining, 0),
        device_requested=False,
        deployment_permitted=False,
    )
    if remaining <= 0:
        return dict(status, action="stop_budget")
    if len(results) < len(packet["contracts"]):
        return dict(
            status,
            action="review_next_calibration",
            next_contract_sha256=packet["contract_sha256"][len(results)],
            needs_patch_state=packet["contracts"][len(results)].get("patch_sha256") is not None,
        )
    subject = dict(
        old_best_evidence_sha256=packet["old_best_evidence_sha256"],
        cohort_sha256=packet["cohort_sha256"],
        captures=captures,
        remaining_card_ns=remaining,
        schema="switch-ascend-calibration-selection/v1",
    )
    return dict(status, action="review_captures", subject=subject)


def _patch_cost(packet, results, pair):
    proof, pin = pair
    allocation = proof["grant"]["allocation_sha256"]
    prior = results[-1]["lease"]["end_ns"] if results else packet["source_end_ns"]
    require(
        digest(proof) == pin
        and proof["closed"][0]["lease"]["start_ns"] >= prior
        and allocation not in packet["allocations"]
        and all(
            allocation != row["grant"]["allocation_sha256"]
            and (
                "patch_state" not in row
                or allocation != row["patch_state"][0]["grant"]["allocation_sha256"]
            )
            for row in results
        ),
        "reused or overlapping handoff probe",
    )
    return proof["settlement"]["settled_card_ns"]


def patch_request(packet, *, expected_sha256, results, result_pins):
    """Derive the next probe from the frozen candidate and released handoff prefix."""
    status = assess(
        packet, expected_sha256=expected_sha256, results=results, result_pins=result_pins
    )
    require(status.get("needs_patch_state") is True, "no pending patch probe")
    c = packet["contracts"][len(results)]
    return dict(
        case=deepcopy(packet["case"]),
        config=deepcopy(c["config"]),
        chunked_prefill=c["chunked_prefill"],
        patch_sha256=c["patch_sha256"],
        archive_sha256=c["archive_sha256"],
        timeout_s=c["timeout_s"],
    ), status["remaining_card_ns"]


def run_probe(
    target,
    *,
    packet,
    expected_sha256,
    results,
    result_pins,
    shared,
    grant,
    grant_sha256,
    approve,
    archive,
    patch,
    prompt_ids=None,
):
    """Spend only a separate grant from the remaining handoff budget. No calibration launch."""
    from switch_ascend_patch_state import run

    args, remaining = patch_request(
        packet, expected_sha256=expected_sha256, results=results, result_pins=result_pins
    )
    _check(grant, grant_sha256)
    require(
        grant["scope"] == "ascend"
        and grant["hardware_sha256"] == packet["hardware_sha256"]
        and grant["resources"] == packet["resources"]
        and grant["allocation_sha256"] not in packet["allocations"]
        and grant["limit_ns"] < remaining
        and _clock("ascend") == packet["clock_sha256"],
        "need independent patch probe funding with calibration credit left",
    )
    calibration.check_allocations(results, grant=grant, clock_sha256=packet["clock_sha256"])
    return run(
        target,
        shared=shared,
        grant=grant,
        grant_sha256=grant_sha256,
        approve=approve,
        archive=archive,
        release=packet["image"]["versions"]["vllm_ascend"],
        patch=patch,
        prompt_ids=prompt_ids,
        **args,
    )


def run_next(
    source,
    target,
    folder,
    *,
    packet,
    expected_sha256,
    results,
    result_pins,
    old_original,
    shared,
    grant,
    grant_sha256,
    approve,
    archive,
    patch=None,
    patch_state=None,
):
    """Run exactly one approved contract. Never issue, extend or reuse a hardware grant."""
    status = assess(
        packet, expected_sha256=expected_sha256, results=results, result_pins=result_pins
    )
    _check(grant, grant_sha256)
    require(
        status["action"] == "review_next_calibration"
        and grant["scope"] == "ascend"
        and grant["review_sha256"] == status["next_contract_sha256"]
        and grant["resources"] == packet["resources"]
        and grant["hardware_sha256"] == packet["hardware_sha256"]
        and grant["allocation_sha256"] not in packet["allocations"]
        and grant["limit_ns"] <= status["remaining_card_ns"],
        "need a fresh, funded grant for this calibration",
    )
    clock = _clock("ascend")
    require(clock == packet["clock_sha256"], "different handoff clock")
    if results:
        calibration.check_allocations(results, grant=grant, clock_sha256=clock)
    contract = packet["contracts"][len(results)]
    side, kwargs = launch_args(packet, contract, old_original)
    if contract.get("patch_sha256") is not None:
        require(callable(patch) and patch_state is not None, "missing patch or state receipt")
        spent = _patch_cost(packet, results, patch_state)
        require(
            type(spent) is int
            and spent > 0
            and grant["limit_ns"] + spent <= status["remaining_card_ns"],
            "patch probe and calibration exceed remaining budget",
        )
        kwargs.update(patch=patch, patch_state=patch_state)
    else:
        require(patch is None and patch_state is None, "unexpected patch at handoff")
    return calibration.run(
        source if side == "source" else target,
        packet["cohort"],
        Path(folder) / status["next_contract_sha256"],
        shared=shared,
        grant=grant,
        grant_sha256=grant_sha256,
        approve=approve,
        archive=archive,
        release=packet["image"]["versions"]["vllm_ascend"],
        **kwargs,
    )


def draft(
    packet,
    *,
    expected_sha256,
    results,
    result_pins,
    selection,
    selection_sha256,
    old_original,
    catalog,
):
    """Re-price only this exact shortlist and never restore credit spent preparing it."""
    status = assess(
        packet, expected_sha256=expected_sha256, results=results, result_pins=result_pins
    )
    require(
        status["action"] == "review_captures"
        and selection_sha256 == digest(selection)
        and digest(
            {
                k: v
                for k, v in selection.items()
                if k not in ("reviewer_sha256", "reprofile_s", "remaining_card_ns")
            }
        )
        == digest({k: v for k, v in status["subject"].items() if k != "remaining_card_ns"})
        and type(selection["remaining_card_ns"]) is int
        and 0 < selection["remaining_card_ns"] <= status["remaining_card_ns"],
        "unapproved captures or excessive dispatch credit",
    )
    return calibration.draft(
        results,
        profile_plan=packet["profile_plan"],
        patch_sha256=packet.get("patch_sha256"),
        selection=selection,
        selection_sha256=selection_sha256,
        case=packet["case"],
        old=packet["old"],
        catalog=catalog,
        old_original=old_original,
        image=packet["image"],
        archive_sha256=packet["archive_sha256"],
        hardware_sha256=packet["hardware_sha256"],
    )
