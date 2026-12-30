"""Bootstrap an incumbent from two configurations of the source model, before switching."""

from copy import deepcopy

import switch_ascend_calibration as calibration
import switch_ascend_control_cost as pricing
import switch_ascend_control_pick as pick
import switch_ascend_incumbent as incumbent
import switch_ascend_review as review
import switch_large_pair as pair
import switch_rewrite_preflight as prep
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

NATIVE, TREATMENT = pricing.ARMS


def control_case(case, old, *, coordinated_dp=False):
    """Use the source in both measured arms. The other checkpoint is never activated."""
    review.require_service_data(case, old)
    review.screen_roles(case, old)
    pick.check_mode(old, coordinated_dp)
    refs = case["checkpoints"]
    require(
        refs.keys() == {"source", "target"}
        and digest(case["hardware"]) == digest(old["hardware"])
        and case.get("max_tokens", 512) == old.get("max_tokens", 512)
        and not any({"control_study", "coordinated_dp"}.intersection(obj) for obj in (case, old)),
        "different control hardware, output cap or direction",
    )
    for profile, side in ((case, "target"), (old, "source")):
        ref = refs[side]
        require(
            ref["name"] == profile["model"]["name"]
            and ref["revision"] == profile["model"].get("revision", ref["revision"])
            and "chunked_prefill" not in profile["baseline"],
            "different control model or chunk override",
        )
    result = deepcopy(
        dict(
            old,
            control_study=pricing.PURPOSE,
            checkpoints=dict(source=refs["target"], target=refs["source"]),
        )
    )
    if coordinated_dp:
        result["coordinated_dp"] = True
    return result


def prepare(
    source,
    target,
    *,
    case,
    old,
    config=None,
    image,
    archive_sha256,
    hardware_sha256,
    auxiliary_layouts=None,
    coordinated_dp=False,
):
    """Read both directories once. Neither an old winner nor a price is required."""
    base = control_case(case, old, coordinated_dp=coordinated_dp)
    refs = base["checkpoints"]
    review.require_framework(image, case, old)
    native = review._image(image, archive_sha256)
    require(
        bound_sha(hardware_sha256) and hardware_sha256 != digest(["unbound", case["hardware"]]),
        "unbound controller hardware",
    )
    roots = dict(source=pair.inventory._local(target), target=pair.inventory._local(source))
    identities = {s + "_id": (row["name"], row["revision"]) for s, row in refs.items()}
    snapshot = pair.inventory.intake(**roots, **identities)
    require(
        digest(snapshot["draft"]["case"]["checkpoints"]) == digest(refs),
        "different source or target bytes",
    )
    status, tokens = pair._encode(roots, snapshot)
    require(status["status"] == "encoded", "need both tokenizers")
    if base["model"]["architecture"] == "qwen3_5":
        screen = pair.search.search(
            base,
            snapshot["architectures"]["target"],
            pair.layout.inspect(roots["target"]),
            snapshot["manifests"]["target"],
            tokens["new"],
            fixed_arm=TREATMENT,
        )
        require(
            (screen["baseline_estimate"] or {}).get("feasible") is True,
            "unverified source control or treatment outside checked 27B capacity",
        )
        choices = pick.propose(old, screen, tokens["new"], coordinated_dp=coordinated_dp)
        if config is None:
            config = choices["selected"]
        require(config is not None, "no compatible control candidate")
    require(type(config) is dict, "need a source configuration")
    profiles = deepcopy(
        dict(
            new=base,
            # The target is only an inactive placeholder in this reversed
            # source study. Its independent screening clock must not run here.
            old=prep.capacity.fixed_profile(case),
            configs={NATIVE: old["baseline"], TREATMENT: config, "old_best": case["baseline"]},
        )
    )
    if auxiliary_layouts is not None:
        profiles["auxiliary_layouts"] = {
            ("source" if k == "target" else "target"): deepcopy(value)
            for k, value in auxiliary_layouts.items()
            if k in refs
        }
        require(auxiliary_layouts.keys() <= refs.keys(), "unexpected auxiliary layout")
    for role, side in prep.SIDES.items():
        prep._config(roots[side], profiles[role])
    effective, cfg = prep._layout(profiles, TREATMENT)
    chunk = effective.get("chunked_prefill", True)
    if base["model"]["architecture"] == "qwen3_5":
        require(
            not choices["native_issues"]
            and chunk is base.get("chunked_prefill", True)
            and any(digest(c["config"]) == digest(cfg) for c in choices["candidates"]),
            "unverified source control or treatment outside checked 27B capacity",
        )
    arms = {}
    for name, role in prep.ROLES.items():
        ref = refs[prep.SIDES[role]]
        settings = profiles["configs"][name]
        runtime = (
            review.host.candidate_identity(image, archive_sha256, cfg, chunk)
            if name == TREATMENT
            else native
        )
        arm = arms[name] = dict(
            model_sha256=ref["weights_sha256"],
            tokenizer_sha256=ref["tokenizer_bundle_sha256"],
            runtime_sha256=runtime,
            hardware_sha256=hardware_sha256,
            devices=settings["tp"] * settings["pp"] * settings["dp"],
        )
        if "stop_contract" in tokens[role]:
            arm["stop_contract"] = deepcopy(tokens[role]["stop_contract"])
    plan = pricing.cost.workload.plan(arms, max_tokens=case.get("max_tokens", 512))
    plan["preflight"] = prep._build(plan, profiles, tokens, snapshot["manifests"])
    prep.check(plan, execution=True)
    incumbent._bind(plan, case, old, image, archive_sha256, hardware_sha256)
    return plan


def _rates(plan, results, selection, selection_sha256, image, archive_sha256):
    require(
        digest(selection) == selection_sha256
        and bound_sha(selection_sha256)
        and selection.keys() == {"reviewer_sha256", "plan_sha256", "cohort_sha256", "captures"}
        and bound_sha(selection["reviewer_sha256"])
        and bound_sha(selection["cohort_sha256"])
        and digest(plan) == selection["plan_sha256"]
        and pricing.marked(plan)
        and set(results) == set(selection["captures"]) == set(pricing.ARMS),
        "need the reviewed source pair, cohort and two calibration originals",
    )
    profiles = plan["preflight"]["profiles"]
    review.require_framework(image, profiles["new"], profiles["old"])
    coordinated_dp = profiles["new"].get("coordinated_dp", False)
    pick.check_mode(profiles["new"], coordinated_dp)
    prices = {}
    target = None
    for name in pricing.ARMS:
        sample, expected = results[name], selection["captures"][name]
        contract = sample["contract"]
        profile, cfg = prep._layout(profiles, name)
        arm = plan["arms"][name]
        coordinated = coordinated_dp and name == TREATMENT
        require(
            expected.keys() == {"contract_sha256", "result_sha256"}
            and contract["name"] == name
            and contract.get("coordinated_dp", False) is coordinated
            and (profile["model"]["architecture"] != "qwen3_5" or (cfg["dp"] > 1) is coordinated)
            and contract["patch_sha256"] is None
            and contract["checkpoint"] == profile["checkpoints"]["target"]
            and contract["arm"] == {k: v for k, v in arm.items() if k != "stop_contract"}
            and contract["cohort_sha256"] == selection["cohort_sha256"]
            and contract["case_sha256"] == digest(profiles["new"])
            and contract["old_sha256"] == digest(profiles["old"])
            and contract["image_sha256"] == digest(image)
            and contract["archive_sha256"] == archive_sha256
            and contract["config"] == cfg
            and contract["chunked_prefill"] is profile.get("chunked_prefill", True)
            and contract["scripts"]
            == {k: script_id("switch_" + k + ".py") for k in calibration.SCRIPTS},
            "different source calibration, runtime or settings",
        )
        fingerprint = digest([contract["slots"], contract["output_limits"], contract["stop_ids"]])
        require(target in (None, fingerprint), "different source calibration inputs")
        target = fingerprint
        rates = calibration.rates(
            sample,
            expected_sha256=expected["result_sha256"],
            expected_contract_sha256=expected["contract_sha256"],
        )
        prices[name] = dict(
            batches=rates,
            arm_sha256=digest(arm),
            settings_sha256=plan["preflight"]["settings_sha256"][name],
        )
    calibration.check_allocations(results.values())
    return prices


def draft(plan, *, results, selection, selection_sha256, image, archive_sha256):
    """Produce a review subject. Only two independently settled calibration runs can price it."""
    arms = _rates(plan, results, selection, selection_sha256, image, archive_sha256)
    price = dict(
        schema=pricing.PRICE, plan_sha256=digest(plan), selection_sha256=selection_sha256, arms=arms
    )
    return _job(plan, price)


def _job(plan, price):
    """Reconstruct the dispatched review from the exact selected schedule."""
    estimate = pricing.estimate(plan, price)
    return dict(
        schema=pricing.PURPOSE,
        plan_sha256=digest(plan),
        price=price,
        estimated_card_ns=estimate["total_ns"],
        hardware_sha256=plan["arms"][NATIVE]["hardware_sha256"],
        scripts={
            k: script_id("switch_" + k + ".py")
            for k in (
                "ascend_control",
                "ascend_control_cost",
                "ascend_control_run",
                "ascend_incumbent",
                "ascend_settlement",
                "ascend_lease",
                "ascend_host",
                "rank_runtime",
                "large_cycle",
                "query_rewrite",
                "rewrite_budget",
                "rewrite_engine",
                "rewrite_task",
                "rewrite_usage",
            )
        },
        device_requested=False,
        deployment_permitted=False,
    )
