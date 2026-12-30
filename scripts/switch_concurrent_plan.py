"""Bind an unpriced target case to local model cards and generation stops. No launch."""

from copy import deepcopy

import switch_ascend_templates as templates
import switch_checkpoint as checkpoint
import switch_concurrent_source as sources
import switch_large_layout as layout
from switch_pair_intake import _local
from switch_trial import digest, require
from switch_tuning import bound_sha


def check_supervisor(settings, configs):
    """Validate all physical layouts before any per-frontend DP normalization."""
    require(type(settings) is dict, "invalid concurrent supervisor settings")
    if "supervisor" not in settings:
        return None  # Older hand-authored reviews did not select a supervisor.
    mode = settings["supervisor"]
    require(type(mode) is str and mode in ("builtin", "external"), "invalid concurrent supervisor")
    if mode == "builtin":
        for cfg in configs:
            require(
                type(cfg) is dict and type(cfg.get("dp")) is int and cfg["dp"] == 1,
                "builtin service requires DP1 on every arm and candidate. "
                "Multi-replica layouts need an explicitly reviewed external supervisor",
            )
    return mode


def resolve(aliases, max_model_len):
    """Select the candidate card for this plan while retaining a common price-book case."""
    require(
        type(aliases) is dict and aliases.keys() == {"new_native", "old_best", "new_optimized"},
        "expected the three served model cards",
    )
    selected = aliases.copy()
    by_length = selected["new_optimized"]
    if type(by_length) is dict:
        require(
            type(max_model_len) is int
            and max_model_len > 0
            and str(max_model_len) in by_length
            and all(
                type(k) is str
                and k.isascii()
                and k.isdecimal()
                and not k.startswith("0")
                and bound_sha(value)
                for k, value in by_length.items()
            )
            and len(set(by_length.values())) == len(by_length) > 1,
            "missing or ambiguous model card for candidate context",
        )
        selected["new_optimized"] = by_length[str(max_model_len)]
    require(all(map(bound_sha, selected.values())), "invalid served model card")
    return selected


def _model(root, profile, ref, manifest):
    info = checkpoint.inventory(root) if manifest is None else manifest
    model = profile["model"]
    require(
        info["schema"] == "switch-checkpoint/v1"
        and checkpoint.pin(info, model["name"], model.get("revision", ref["revision"])) == ref
        and bound_sha(info["weights_sha256"])
        and all(
            digest(info[k]) == digest(model[k])
            for k in (
                "config_sha256",
                "architecture",
                "dtype",
                "weight_index_sha256",
                "max_position_embeddings",
                "parameter_count",
            )
        )
        and "chunked_prefill" not in profile["baseline"],
        "different service checkpoint, tokenizer or profile",
    )
    if manifest is not None:
        # Handoff already has verified weight manifests. Never substitute stale local metadata.
        files = checkpoint._inventory(root)
        index = layout.files.INDEX
        index_pin = None
        if index in files:
            body, index_pin = layout._read(root / index, layout.files.MAX_JSON, index=True)
            files.pop(index)
            require(set(body["weight_map"].values()) == files.keys(), "changed service shard set")
        require(
            index_pin == info["index_sha256"]
            and len(files) == info["shards"]
            and checkpoint._read(root)[1]
            == {**info["tokenizer_files"], "config.json": info["config_sha256"]},
            "different service checkpoint metadata",
        )
    stops = templates.inspect_model(root)["stop_ids"]
    require(
        all(n < min(info["vocab_size"], 2**31) for n in stops), "generation stop outside vocabulary"
    )
    return info["max_position_embeddings"], stops


def prepare(
    source,
    target,
    *,
    case,
    old,
    candidates,
    image,
    frontend,
    session_s,
    cleanup_s,
    timeout_s,
    supervisor="builtin",
    patch_sha256=None,
    manifests=None,
):
    """Prepare before freezing the cohort. Passed manifests must be the verified pair."""
    import switch_ascend_review as review
    import switch_ascend_profile_batch as batch

    budget = review.dispatch.budget
    priced = {
        "price",
        budget.PIN,
        budget.funding.PIN,
        budget.separation.PIN,
        batch.PIN,
        batch.PROMPTS,
    }
    require(
        type(case) is dict
        and type(old) is dict
        and not priced.intersection(case)
        and not priced.intersection(old)
        and not {"coordinated_dp", "control_study"}.intersection(case)
        and not {"concurrent_validation", "control_study"}.intersection(old)
        and type(candidates) is list
        and candidates
        and all(type(c) is dict for c in candidates)
        and (
            manifests is None
            or type(manifests) is dict
            and manifests.keys() == {"source", "target"}
            and all(type(m) is dict for m in manifests.values())
        )
        and (patch_sha256 is None or bound_sha(patch_sha256))
        and all(type(t) is int and t > 0 for t in (session_s, cleanup_s, timeout_s))
        and timeout_s <= 3600
        and timeout_s + cleanup_s <= session_s <= 86400,
        "need unpriced profiles, candidate layouts and explicit service time limits",
    )
    roots = dict(source=_local(source).absolute(), target=_local(target).absolute())
    require(
        all(p.is_dir() and p.resolve(strict=True) == p for p in roots.values())
        and not roots["source"].samefile(roots["target"]),
        "need two distinct local service checkpoints",
    )
    try:
        check_supervisor(
            {"supervisor": supervisor}, [old["baseline"], case["baseline"], *candidates]
        )
        review.require_service_data(case, old)
        review.require_framework(image, case, old)
        review.screen_roles(case, old)
        require(
            sources.checked(frontend)["version"] == image["versions"]["vllm_ascend"]
            and digest(case["hardware"]) == digest(old["hardware"]),
            "different serving image or hardware",
        )
        old_dp = review.coordinated_old(old, image)
        new_dp = review.target_mode(case, image, patch_sha256)
        limits, stop_ids = {}, {}
        for role, side in review.prep.SIDES.items():
            limits[role], stop_ids[role] = _model(
                roots[side],
                old if role == "old" else case,
                case["checkpoints"][side],
                None if manifests is None else manifests[side],
            )
        native = case["baseline"]
        devices = native["tp"] * native["dp"] * native["pp"]
        require(devices <= case["hardware"]["devices"], "insufficient service devices")

        def card(name, config):
            role = review.prep.ROLES[name]
            model = str(roots[review.prep.SIDES[role]])
            profile = old if role == "old" else case
            cfg = config.copy()
            chunk = cfg.pop("chunked_prefill", profile.get("chunked_prefill", True))
            options = review.launch.engine_args(model, cfg, chunk, devices)
            if name == "new_optimized" and new_dp:
                review.paired_layout(cfg)
            if name == "old_best" and old_dp or name == "new_optimized" and new_dp:
                options["data_parallel_size"] = 1
            require(
                not cfg["prefix_cache"]
                and cfg["max_model_len"] <= limits[role]
                and not review.launch.sync_issues(options),
                "unsupported service layout or context",
            )
            return digest(
                dict(id=model, root=model, parent=None, max_model_len=cfg["max_model_len"])
            )

        table = {str(c["max_model_len"]): card("new_optimized", c) for c in candidates}
        aliases = dict(
            old_best=card("old_best", old["baseline"]),
            new_native=card("new_native", native),
            new_optimized=table if len(table) > 1 else next(iter(table.values())),
        )
        spec = dict(
            supervisor=supervisor,
            aliases=aliases,
            source=deepcopy(frontend),
            stop_ids=stop_ids,
            session_s=session_s,
            cleanup_s=cleanup_s,
            timeout_s=timeout_s,
        )
        if patch_sha256 is not None:
            spec["patch_sha256"] = patch_sha256
        require(
            digest(case.get("concurrent_validation", spec)) == digest(spec),
            "different existing service contract",
        )
        return dict(deepcopy(case), concurrent_validation=spec)
    except (AttributeError, TypeError, KeyError) as exc:
        raise ValueError("incomplete service planning inputs") from exc
