"""Bind query-rewrite schedules to two local encoders and three execution layouts."""

from copy import deepcopy
from pathlib import Path
import hashlib
import json

import switch_arch
import switch_auxiliary
import switch_checkpoint
import switch_rewrite_capacity as capacity
import switch_rewrite_search
import switch_rewrite_tokenizer as tokenizer
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SCHEMA = "switch-rewrite-preflight/v1"
ROLES = {"new_native": "new", "new_optimized": "new", "old_best": "old"}
SIDES = {"new": "target", "old": "source"}


def _config(root, case):
    arch = switch_arch.inspect_config(root)
    raw = (Path(root) / "config.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == arch["sha256"], "model config changed")
    config = json.loads(raw.decode("utf-8-sig"))
    vision = config.get("vision_config") or config.get("text_config", {}).get("vision_config")
    model = case["model"]
    if vision is not None:
        model.setdefault("vision_config", vision)
    if arch.get("layer_types"):
        model.setdefault("layer_types", arch["layer_types"])
    require(
        model["config_sha256"] == arch["sha256"]
        and model["architecture"] == arch["model_type"]
        and digest(model["structure"]) == digest(arch["features"])
        and model.get("layer_types", arch["layer_types"]) == arch["layer_types"]
        and digest(model.get("vision_config")) == digest(vision),
        "planner model or vision layout disagrees with local configuration",
    )


def _tokens(plan, side, tokens, model):
    require(
        tokens["schema"] == "switch-rewrite-tokenizer/v1"
        and tokens["config_sha256"] == model["config_sha256"]
        and tokens["max_position_embeddings"] == model["max_position_embeddings"]
        and type(tokens["vocab_size"]) is int
        and tokens["vocab_size"] > 0
        and bound_sha(tokens["tokenizer_json_sha256"])
        and tokens["weights_verified"] is False
        and tokens["service_evidence"] is False,
        "different tokenizer config or context",
    )
    for name, role in ROLES.items():
        if side == role:
            require(
                tokens["tokenizer_bundle_sha256"] == plan["arms"][name]["tokenizer_sha256"],
                "tokenizer bundle differs from benchmark arm",
            )
    order = [g[0] for key in ("batches", "coverage") for g in plan[key][0]["groups"]]
    require(
        digest(order) == tokens["request_order_sha256"]
        and tokens["requests"].keys() == plan["prompts"].keys(),
        "different request order",
    )
    for key, row in tokens["requests"].items():
        require(
            set(row) == {"input_tokens", "prompt_sha256", "input_ids_sha256"}
            and row["prompt_sha256"] == plan["prompts"][key]
            and bound_sha(row["input_ids_sha256"])
            and row["input_ids_sha256"] != digest([])
            and type(row["input_tokens"]) is int
            and row["input_tokens"] >= 7,
            "missing or impossible raw ChatML tokenization",
        )


def settings(cfg, chunked_prefill):
    """Digest the actual planner settings and chunk mode, separately from image identity."""
    return digest(dict(config=cfg, chunked_prefill=chunked_prefill))


def _layout(profiles, name):
    case = profiles[ROLES[name]]
    cfg = profiles["configs"][name].copy()
    if "chunked_prefill" in cfg:
        case = dict(case, chunked_prefill=cfg.pop("chunked_prefill"))
    return case, cfg


def describe(tokens):
    rows = [r["input_tokens"] for r in tokens["requests"].values()]

    def stats(counts):
        return dict(
            rows=len(counts),
            longest=max(counts),
            shortest=min(counts),
            p95=sorted(counts)[(95 * len(counts) - 1) // 100],
        )

    import switch_query_rewrite as workload

    return dict(
        config_sha256=tokens["config_sha256"],
        tokenizer_bundle_sha256=tokens["tokenizer_bundle_sha256"],
        tokenizers_version=tokens["tokenizers_version"],
        max_position_embeddings=tokens["max_position_embeddings"],
        rows=len(rows),
        tokens_sha256=digest(tokens),
        primary=stats(rows[: workload.COMMON]),
        coverage=stats(rows[workload.COMMON :]),
        weights_verified=False,
        device_requested=False,
        timing_measured=False,
    )


def inspect_pair(entry, source, target, prompts):
    """Keep config-only model review available even with no usable tokenizer."""
    if "checkpoints" not in entry:
        return dict(status="needs_checkpoint_pair")
    result = {}
    for role, root in (("source", source), ("target", target)):
        try:
            audit = tokenizer.inspect(root, prompts)
        except (ValueError, OSError):
            result[role] = dict(status="review_tokenizer")
            continue
        checkpoint = entry["checkpoints"][role]
        require(
            all(checkpoint[k] == audit[k] for k in ("config_sha256", "tokenizer_bundle_sha256")),
            "tokenizer differs from inspected checkpoint",
        )
        result[role] = dict(status="encoded", **describe(audit))
    ok = all(row["status"] == "encoded" for row in result.values())
    return dict(status="encoded" if ok else "review_tokenizer", **result)


def _build(plan, profiles, tokens, manifests):
    require(
        profiles.keys() >= {"new", "old", "configs"}
        and profiles.keys() <= {"new", "old", "configs", "auxiliary_layouts"}
        and profiles["configs"].keys() == ROLES.keys()
        and tokens.keys() == SIDES.keys()
        and (manifests is None or set(manifests) == set(SIDES.values())),
        "expected old and new profiles and three execution configs",
    )
    require(
        digest(profiles["new"]["hardware"]) == digest(profiles["old"]["hardware"]),
        "different hardware assumptions",
    )
    diagnostics = plan["scope"] != "offline_engine"
    for side, label in SIDES.items():
        case, tok = profiles[side], tokens[side]
        model = case["model"]
        _tokens(plan, side, tok, model)
        if case.get("synthetic") or case.get("fixture"):
            diagnostics = True
        if manifests is not None:
            m = manifests[label]
            require(
                m["schema"] == "switch-checkpoint/v1"
                and m["architecture"] == model["architecture"]
                and all(
                    digest(model[k]) == digest(m[k])
                    for k in (
                        "weight_index_sha256",
                        "parameter_count",
                        "dtype",
                        "config_sha256",
                        "max_position_embeddings",
                    )
                )
                and all(m[k] == tok[k] for k in ("vocab_size", "tokenizer_bundle_sha256"))
                and m["tokenizer_files"]["tokenizer.json"] == tok["tokenizer_json_sha256"]
                and all(
                    m["weights_sha256"] == plan["arms"][name]["model_sha256"]
                    for name, role in ROLES.items()
                    if role == side
                ),
                "checkpoint weights, tokenizer or dimensions differ from plan",
            )
    if tokens["old"]["tokenizer_bundle_sha256"] == tokens["new"]["tokenizer_bundle_sha256"]:
        require(
            digest(tokens["old"]["requests"]) == digest(tokens["new"]["requests"]),
            "same tokenizer produced different sequences",
        )
    gaps = (
        {}
        if manifests is None
        else switch_auxiliary.gaps(manifests, profiles.get("auxiliary_layouts", {}))
    )
    reports, pins = {}, {}
    for name, side in ROLES.items():
        case, cfg = _layout(profiles, name)
        timed = "traffic" in case
        if timed:
            require(
                side == "new" and manifests is not None and not diagnostics,
                "screening traffic only belongs to the verified engine target",
            )
            capacity.check_target(case, manifests["target"])
        reports[name] = capacity.inspect(
            plan,
            tokens[side],
            capacity.fixed_profile(case) if timed else case,
            cfg,
            arm=name if manifests is not None and not diagnostics else None,
        )
        if timed:
            reports[name]["screen_traffic_sha256"] = capacity.screen_trace(case)
            reports[name]["screen_case_sha256"] = digest(case)
        pins[name] = settings(cfg, case.get("chunked_prefill", True))
    feasible = all(r["feasible"] for r in reports.values())
    return dict(
        schema=SCHEMA,
        base_plan_sha256=digest(plan),
        profiles=profiles,
        tokens=tokens,
        manifests=manifests,
        scripts={
            n: script_id("switch_" + n + ".py")
            for n in (
                "query_rewrite",
                "rewrite_dataset",
                "rewrite_preflight",
                "rewrite_capacity",
                "rewrite_tokenizer",
                "rewrite_search",
                "rewrite_capture",
                "rewrite_metrics",
                "rewrite_execution",
                "rewrite_timing",
                "rewrite_feedback",
                "space",
                "checkpoint",
                "arch",
                "auxiliary",
                "weight_files",
                *(("traffic", "large_layout") if "traffic" in profiles["new"] else ()),
            )
        },
        settings_sha256=pins,
        capacity=reports,
        layout_gaps=gaps,
        feasibility_checked=True,
        feasible=feasible,
        weights_verified=manifests is not None,
        engine_inputs_checked=feasible and manifests is not None and not gaps and not diagnostics,
        device_requested=False,
        service_evidence=False,
        quality_evidence=False,
        deployment_permitted=False,
    )


def prepare(plan, profiles, *, new, old, verify_weights=False, path=None):
    """Prepare a separate plan, without altering the source plan or the engine."""
    import switch_query_rewrite as workload

    require("preflight" not in plan and type(verify_weights) is bool, "expected an unprepared plan")
    dataset = workload.DATA if path is None else path
    workload.check(plan, dataset)
    prompts = workload.corpus(dataset)
    tokens, manifests = {}, {} if verify_weights else None
    profiles = deepcopy(profiles)
    for side, root in (("new", new), ("old", old)):
        tokens[side] = tokenizer.inspect(root, prompts)
        _config(root, profiles[side])
        if verify_weights:
            manifests[SIDES[side]] = switch_checkpoint.inventory(root)
    frozen = deepcopy(plan)
    frozen["preflight"] = _build(plan, profiles, tokens, manifests)
    return frozen


def check(plan, *, execution=False):
    """Recompute all capacity decisions from frozen inputs without loading any model."""
    p = plan.get("preflight")
    require(
        type(p) is dict and p.get("schema") == SCHEMA, "missing tokenizer and capacity preflight"
    )
    base = {k: v for k, v in plan.items() if k != "preflight"}
    expected = _build(base, p["profiles"], p["tokens"], p["manifests"])
    require(digest(expected) == digest(p), "preflight or implementation drift")
    if execution:
        require(p["feasible"], "inadmissible fixed batch")
        if plan["scope"] == "offline_engine":
            require(p["engine_inputs_checked"], "engine requires checked weights and layouts")


def summary(plan):
    p = plan["preflight"]
    base = {k: v for k, v in plan.items() if k != "preflight"}
    profiles = p["profiles"]

    def fixed_layout(name):
        case, cfg = _layout(profiles, name)
        return capacity.fixed_profile(case), cfg

    advice = {
        name: switch_rewrite_search.suggest(
            base, p["tokens"][side], *fixed_layout(name), p["capacity"][name]
        )
        for name, side in ROLES.items()
    }
    return dict(
        plan_sha256=digest(plan),
        preflight_sha256=digest(p),
        configuration_review=advice,
        engine_rank_steps_required=True,
        engine_inputs_checked=p["engine_inputs_checked"],
        weights_verified=p["weights_verified"],
        layout_gaps=p["layout_gaps"],
        feasible=p["feasible"],
        capacity={
            name: [
                dict(
                    batch=b["batch"],
                    feasible=b["feasible"],
                    reasons=b["reasons"],
                    longest=b["worst_request"],
                    peak_step_tokens=b["worst_batch"]["step_tokens"],
                    hbm_headroom_gib=b["estimate"].get("headroom_gib"),
                )
                for b in report["batches"]
            ]
            for name, report in p["capacity"].items()
        },
        timing_measured=False,
        deployment_permitted=False,
        device_requested=False,
    )
