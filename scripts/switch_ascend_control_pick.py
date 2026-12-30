"""Choose a first source control from actual fixed groups, without timing or launching it."""

from copy import deepcopy
from fractions import Fraction

import switch_ascend_engine as engine
import switch_ascend_screen_check as screening
import switch_rewrite_capacity as capacity
import switch_rewrite_dataset as dataset
import switch_space
from switch_trial import digest, require, script_id


def options(profile, config):
    return engine.engine_args(
        profile["model"]["name"],
        config,
        profile.get("chunked_prefill", True),
        config["dp"] * config["tp"] * config["pp"],
    )


def _rounds(groups, lengths, threshold):
    """Minimum rounds to submit the last prefill in each uncached group, before stalls."""
    return [
        sum(
            max((lengths[key] + threshold - 1) // threshold for key in group) if threshold else 1
            for group in spec["groups"]
        )
        for spec in groups
    ]


def _bounds(work, lengths, args):
    return {
        name: _rounds(work[name], lengths, args["long_prefill_token_threshold"])
        for name in ("batches", "coverage")
    }


def _order(entry, base):
    # The tail validates coverage. Do not select for speed on the supplemental rows.
    ratios = [Fraction(n, b) for n, b in zip(entry["rounds"]["batches"], base["batches"])]
    return (
        max(ratios),
        sum(ratios),
        len(entry["changed"]),
        -entry["estimated_headroom_gib"],
        entry["engine_sha256"],
        digest(entry["config"]),
    )


def check_mode(profile, coordinated_dp):
    """Only explicit source comparisons can use the reviewed dense multi-frontend mode."""
    require(type(coordinated_dp) is bool, "need an explicit control mode")
    if coordinated_dp:
        model = profile["model"]
        require(
            profile["baseline"]["dp"] == 1
            and model["architecture"] == "qwen3_5"
            and model["framework"]
            in (
                "vllm=0.30.0|vllm_ascend=0.30.0|cann=9.2.1",
                "vllm=0.30.0+empty|vllm_ascend=0.30.0|cann=9.2.1",
            ),
            "coordinated control requires a native DP1 baseline on the reviewed 0.30.0 stack",
        )


def propose(profile, space, tokens, *, coordinated_dp=False):
    """Compare a single native frontend with either a sync or a coordinated treatment."""
    check_mode(profile, coordinated_dp)
    require(
        space.get("screen_traffic_sha256") == capacity.screen_trace(profile),
        "different control screening traffic",
    )
    base = profile["baseline"]
    native = options(profile, base)
    work = dataset._workload(dataset.corpus())
    fixed = space["fixed_batches"]
    require(
        fixed["dataset_sha256"] == dataset.SHA256
        and fixed["tokens_sha256"] == digest(tokens)
        and fixed["widths"] == list(dataset.WIDTHS)
        and fixed["max_tokens"] == profile.get("max_tokens", 512)
        and tokens["config_sha256"] == profile["model"]["config_sha256"] == space["config_sha256"]
        and space["baseline_estimate"]["feasible"] is True
        and len(space["candidates"]) == len(space["estimates"])
        and tokens["requests"].keys() == work["prompts"].keys(),
        "different control workload, tokenizer, model or capacity screen",
    )
    dataset.check_token_bindings(work["prompts"], tokens["requests"])
    lengths = {k: row["input_tokens"] for k, row in tokens["requests"].items()}
    require(all(type(n) is int and n > 0 for n in lengths.values()), "invalid control lengths")
    before = _bounds(work, lengths, native)
    blocked = engine.sync_issues(native)
    candidates, deferred = [], []
    caps = [w["output_tokens"] for w in profile["workloads"]]
    groups = [[{"input_tokens": w["input_tokens"]}] * w["batch"] for w in profile["workloads"]]
    chunked = profile.get("chunked_prefill", True)
    for cfg, cost in zip(space["candidates"], space["estimates"]):
        args = options(profile, cfg)
        changes = sorted(k for k in args if args[k] != native[k])
        if coordinated_dp:
            # Keep the global topology for capacity, distinctness and pricing.
            # Each independent local engine must still satisfy every sync limit.
            issues = engine.sync_issues(dict(args, data_parallel_size=1))
            if cfg["dp"] <= 1:
                issues.append("coordinated_dp_required")
        else:
            issues = engine.sync_issues(args)
        if not changes:
            issues.append("same_engine")
        if (
            not cost["feasible"]
            or cost["headroom_gib"] < 0
            or cost["devices"] != space["baseline_estimate"]["devices"]
            or not screening.fits(cfg, chunked, groups, caps)
            or not switch_space.estimate(profile, cfg)["feasible"]
        ):
            issues.append("capacity")
        if issues:
            deferred.append(dict(config_sha256=digest(cfg), reasons=issues))
            continue
        candidates.append(
            dict(
                config=deepcopy(cfg),
                engine_sha256=digest(args),
                changed=changes,
                rounds=_bounds(work, lengths, args),
                estimated_headroom_gib=cost["headroom_gib"],
            )
        )
    ordered = []
    seen = set()
    for entry in sorted(candidates, key=lambda e: _order(e, before)):
        key = entry["engine_sha256"]
        if key in seen:
            deferred.append(
                dict(config_sha256=digest(entry["config"]), reasons=["duplicate_engine"])
            )
        else:
            seen.add(key)
            ordered.append(entry)
    selected = ordered[0] if ordered and not blocked else None
    return dict(
        schema="switch-ascend-control-pick/v1",
        native_issues=blocked,
        native_rounds=before,
        widths=list(dataset.WIDTHS),
        dataset_sha256=dataset.SHA256,
        tokenization_sha256=digest(tokens),
        screen_sha256=digest(space),
        profile_sha256=digest(profile),
        source_sha256=script_id("switch_ascend_control_pick.py"),
        engine_script_sha256=script_id("switch_ascend_engine.py"),
        candidates=ordered,
        deferred=sorted(deferred, key=lambda row: row["config_sha256"]),
        selected=deepcopy(selected["config"]) if selected else None,
        action="review_config" if selected else "revise_control_space",
        reviewed=False,
        timing_measured=False,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
