"""Screen offline capacity for the supported 27B layout. Never admit a serving run."""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

from switch_large_layout import TEXT, VISION
import switch_rewrite_capacity as capacity
import switch_rewrite_dataset as dataset
import switch_space
from switch_trial import digest, require
from switch_tuning import bound_sha

TEMPLATE = Path(__file__).resolve().parents[1] / "configs/switch_joint.json"
DISABLED = ("prefix_cache", "mtp", "graph", "gdn")


def _inventory(case, arch, layout, manifest):
    require(
        layout["schema"] == "switch-large-layout/v1"
        and layout["config_sha256"] == arch["sha256"]
        and arch["model_type"] == "qwen3_5"
        and arch["layer_types"] == TEXT["layer_types"],
        "different large model layout",
    )
    estimate = layout["estimated_parameters"]
    upper = layout["memory"]["weight_upper_bytes"]
    components = layout["components"]
    require(
        estimate == sum(components[k]["parameters"] for k in ("text", "mtp", "vision"))
        and upper >= 2 * estimate,
        "inconsistent layout estimates",
    )
    model = case["model"]
    index = layout["index"]
    if index is not None:
        model["weight_index_sha256"] = index["sha256"]
    if manifest is not None:
        require(
            manifest["schema"] == "switch-checkpoint/v1"
            and manifest["architecture"] == arch["model_type"]
            and manifest["config_sha256"] == arch["sha256"]
            and manifest["dtype"] == "BF16"
            and manifest["max_position_embeddings"] == TEXT["max_position_embeddings"]
            and manifest["vocab_size"] == TEXT["vocab_size"]
            and (index is None or manifest["index_sha256"] == index["sha256"])
            and bound_sha(manifest["weights_sha256"])
            and bound_sha(manifest["tokenizer_bundle_sha256"])
            and type(manifest["parameter_count"]) is int
            and manifest["parameter_count"] >= components["text"]["parameters"]
            and type(manifest["total_bytes"]) is int
            and manifest["total_bytes"] >= 2 * manifest["parameter_count"],
            "different checkpoint inventory",
        )
        model["weight_index_sha256"] = manifest["weight_index_sha256"]
        estimate = max(estimate, manifest["parameter_count"])
        upper = max(upper, manifest["total_bytes"])
    # Only switch_space consumes the framework and index fields of the template.
    # They are not exported as model identity or as an authenticated case.
    model.update(
        architecture=arch["model_type"],
        config_sha256=arch["sha256"],
        dtype="BF16",
        structure=arch["features"],
        layer_types=arch["layer_types"],
        max_position_embeddings=TEXT["max_position_embeddings"],
        parameter_count=estimate,
        vision_config=VISION,
    )
    return estimate, upper


def _fixed(case, tokens, manifest, *, fixed_arm=None):
    plan = dataset._workload(dataset.corpus())
    prompts, requests = plan["prompts"], tokens["requests"]
    require(
        tokens["schema"] == "switch-rewrite-tokenizer/v1"
        and tokens["config_sha256"] == case["model"]["config_sha256"]
        and tokens["max_position_embeddings"] == TEXT["max_position_embeddings"]
        and tokens["vocab_size"] == TEXT["vocab_size"]
        and bound_sha(tokens["tokenizer_bundle_sha256"])
        and bound_sha(tokens["tokenizer_json_sha256"])
        and (
            manifest is None
            or tokens["tokenizer_bundle_sha256"] == manifest["tokenizer_bundle_sha256"]
        )
        and tokens["request_order_sha256"] == digest(list(prompts))
        and type(requests) is dict
        and prompts.keys() == requests.keys(),
        "unbound target tokenization",
    )
    lengths = {}
    for i, (k, prompt) in enumerate(prompts.items(), 1):
        record = requests[k]
        require(
            record["prompt_sha256"] == prompt
            and capacity._count(record["input_tokens"])
            and bound_sha(record["input_ids_sha256"])
            and record["input_ids_sha256"] != digest([]),
            "invalid target tokenization",
        )
        lengths[k] = (i, record["input_tokens"])
    dataset.check_token_bindings(prompts, requests)
    maximum = max(size for _, size in lengths.values())
    output = case.get("max_tokens", 512)
    require(capacity._count(output), "invalid generation cap")
    case["workloads"] = [
        dict(batch=n, input_tokens=maximum, output_tokens=output, weight=1) for n in dataset.WIDTHS
    ]
    bound = manifest is not None and capacity.routed(case, fixed_arm)

    @lru_cache(maxsize=128)
    def peaks(dp, chunk):
        # With MTP disabled, each later decoding slot demands at most one
        # token. Keep the actual groups (including padded tail) on every DP.
        sizes = {}
        for segment in ("batches", "coverage"):
            for spec in plan[segment]:
                width = spec["batch"]
                slots = (width + dp - 1) // dp
                values = [
                    capacity._group(
                        [lengths[k][1] for k in group],
                        slots,
                        chunk,
                        0,
                        output,
                        routed_dp=dp if bound and dp > 1 else None,
                    )
                    for group in spec["groups"]
                ]
                sizes.setdefault(str(width), {})[segment] = max(v["step_tokens"] for v in values)
        return sizes

    return peaks, dict(
        dataset_sha256=dataset.SHA256,
        tokens_sha256=digest(tokens),
        rows=dataset.ROWS,
        main=dataset.COMMON,
        tail=dataset.ROWS - dataset.COMMON,
        widths=list(dataset.WIDTHS),
        padding=[spec["padding"] for spec in plan["coverage"]],
        max_input_tokens=maximum,
        max_tokens=output,
        count_balanced_dp_assumed=not bound,
        **({"round_robin_arm": fixed_arm} if bound else {}),
    )


def _restrict(case):
    """Use one bounded design for fixed capacity, calibration and priced replay."""
    for key in DISABLED:
        require(
            case["baseline"][key] == 0 and 0 in case["space"][key],
            "unverified large-model switch",
        )
        case["space"][key] = [0]
        case["limits"]["allow_" + key] = False


def reviewed_space(case, keys):
    """Re-estimate exactly the reviewed fixed treatments on the screening workloads."""
    profile = deepcopy(case)
    _restrict(profile)
    require(
        0 < len(set(keys)) == len(keys) <= profile["max_candidates"],
        "invalid large-model shortlist size",
    )

    def quoted(cfg, info):
        if digest(cfg) not in keys:
            return dict(feasible=False, reason="outside_review")
        return info

    space = switch_space.enumerate_space(profile, review=quoted)
    require(
        set(map(digest, space["candidates"])) == set(keys)
        and all(
            row["devices"] == space["baseline_estimate"]["devices"] for row in space["estimates"]
        ),
        "reviewed configuration outside the bounded screening design",
    )
    return space


def _priced_dispatch(case, reserves):
    """Select the fixed 27B design only for an engine book bound to this target."""
    model = case["model"]
    entries = reserves.get("entries")
    if not (
        "price" in case
        and "checkpoints" in case
        and model.get("layer_types") == TEXT["layer_types"]
        and model["structure"]["hidden_size"] == TEXT["hidden_size"]
        and model["max_position_embeddings"] == TEXT["max_position_embeddings"]
        and entries
        and all(
            row["plan"]["scope"] == "offline_engine"
            and row["plan"]["preflight"]["engine_inputs_checked"] is True
            and "operator_sha256" not in row["plan"]["arms"]["new_optimized"]
            for row in entries
        )
    ):
        return False
    # Dispatch adds these bindings after pricing. budget.attach subsequently
    # rebuilds every entry and validates the common controls and manifests.
    pre = entries[0]["plan"]["preflight"]
    target = pre["manifests"]["target"]
    matched = capacity.same_screen(case, pre["profiles"]["new"])
    return (
        target["architecture"] == model["architecture"]
        and target["config_sha256"] == model["config_sha256"]
        and digest(target) == case["checkpoints"]["target"]["manifest_sha256"]
        and matched
    )


def screening_space(case, reserves):
    """Use one identical design for ranking, capture authorization and replay."""
    if reserves is None or case["model"]["architecture"] != "qwen3_5":
        return switch_space.enumerate_space(case)
    require(
        isinstance(reserves, dict)
        and digest(reserves) == case.get("rewrite_reserves_sha256")
        and isinstance(reserves.get("quotes"), dict),
        "missing or different rewrite reservation",
    )
    if not _priced_dispatch(case, reserves):
        return switch_space.enumerate_space(case)
    return reviewed_space(case, reserves["quotes"])


def search(case, arch, layout, manifest=None, tokens=None, *, fixed_arm=None):
    """Return bounded alternatives, not an engine configuration or an execution request."""
    result = dict(
        schema="switch-large-search/v1",
        scope="offline_capacity",
        status="unsupported",
        candidates=[],
        estimates=[],
        baseline_estimate=None,
        evaluated=0,
        rejected={},
        timing_measured=False,
        service_evidence=False,
        reviewed=False,
        device_requested=False,
        deployment_permitted=False,
    )
    if layout.get("status") not in ("config_only", "index_keys_match"):
        return dict(result, reason=layout.get("status", "missing_layout"))
    case = json.loads(TEMPLATE.read_bytes()) if case is None else deepcopy(case)
    if "traffic" in case:
        if manifest is None or tokens is None or layout["status"] != "index_keys_match":
            return dict(result, reason="standalone_text_only")
        capacity.check_target(case, manifest)
        result["screen_traffic_sha256"] = capacity.screen_trace(case)
        # _fixed replaces the workloads with the 357-row grouping. Never
        # attach its derived route assumptions to the original timed cohort.
        case = capacity.fixed_profile(case)
    if (
        case.get("batch_timeout_ms")
        or {"speculation", "hypic_replay"}.intersection(case)
        or any("vision" in w for w in case["workloads"])
    ):
        return dict(result, reason="standalone_text_only")
    base = case["baseline"]
    if any(base[k] != 0 or 0 not in case["space"][k] for k in DISABLED):
        return dict(result, reason="unverified_switch")
    _restrict(case)
    count, upper = _inventory(case, arch, layout, manifest)
    peaks = None
    if tokens is not None:
        peaks, result["fixed_batches"] = _fixed(case, tokens, manifest, fixed_arm=fixed_arm)
    result.update(
        config_sha256=arch["sha256"],
        parameter_count=count,
        weight_bytes=upper,
        assumptions=dict(
            workload="query_rewrite" if peaks else "template_workloads",
            weight_basis="layout_and_inventory_max" if manifest else "layout_upper",
            hardware="case_only",
            replicated=["vision", "mtp", "extra_precision_bytes"],
            disabled=list(DISABLED),
            identity_verified=False,
            equal_devices=bool(peaks),
        ),
    )
    mtp = layout["components"]["mtp"]["bf16_bytes"]
    first = switch_space.estimate(case, base)
    if not first["feasible"]:
        if peaks and first["reason"] == "token_budget":
            chunk = base["prefill_chunk"] if case.get("chunked_prefill", True) else 2**31
            first["peak_tokens"] = peaks(base["dp"], chunk)
        return dict(result, status="infeasible_baseline", baseline_estimate=first)

    def review(cfg, row):
        # switch_space already replicates vision. Reserve the unreplicated
        # fraction of the MTP weights too, even with speculation switched off.
        correction = 1.05 * (mtp * 0.98 * (1 - 1 / (cfg["tp"] * cfg["pp"])) + upper - 2 * count)
        gib = correction / 2**30
        item = dict(
            row,
            weights_gib=row["weights_gib"] + gib,
            peak_gib=row["peak_gib"] + gib,
            headroom_gib=row["headroom_gib"] - gib,
        )
        if item["headroom_gib"] < 0:
            return dict(item, feasible=False, reason="replicated_weights_hbm")
        if peaks:
            if item["devices"] != first["devices"]:
                return dict(item, feasible=False, reason="arm_devices")
            chunk = cfg["prefill_chunk"] if case.get("chunked_prefill", True) else 2**31
            demand = peaks(cfg["dp"], chunk)
            item["peak_tokens"] = deepcopy(demand)
            if max(max(r.values()) for r in demand.values()) > cfg["max_num_batched_tokens"]:
                return dict(item, feasible=False, reason="fixed_token_budget")
        return item

    # A dedicated external-DP shortlist cannot spend its only slot on DP1.
    # The native baseline remains a separate, independently verified control.
    replicas = peaks and result["fixed_batches"].get("round_robin_arm") == "new_optimized"

    def treatment(cfg, row):
        if replicas:
            if cfg["dp"] == 1:
                return dict(feasible=False, reason="coordinated_dp_required")
            if case.get("target_replicas") and cfg["pp"] != 1:
                return dict(feasible=False, reason="target_replica_pipeline")
        return review(cfg, row)

    space = switch_space.enumerate_space(case, review=treatment)
    baseline = review(base, space["baseline_estimate"])
    return dict(
        result,
        candidates=space["candidates"],
        estimates=space["estimates"],
        status="capacity_only" if space["candidates"] else "no_candidate",
        baseline_estimate=baseline,
        evaluated=space["evaluated"],
        rejected=space["rejected"],
        truncated=space["truncated"],
        outside_shortlist=space["accepted_before_limit"] - len(space["candidates"]),
    )
