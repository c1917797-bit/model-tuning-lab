"""Local model switch planning. Never materialize the full model or start an engine."""

import json

import switch_large_evidence as evidence
import switch_concurrent_gate as gate
import switch_large_feedback as feedback
import switch_large_layout as layout
import switch_large_search as search
import switch_pair_intake as inventory
import switch_rewrite_dataset as dataset
import switch_rewrite_preflight as prep
import switch_transition
from switch_trial import digest, require, script_id

CATALOG = search.TEMPLATE.with_name("switch_qwen36_qwen38.json")
SCRIPTS = (
    "pair_run pair_intake large_pair large_evidence large_feedback large_layout large_search "
    "large_metrics large_quality large_tokens large_rank rewrite_dataset rewrite_preflight "
    "rewrite_capacity rewrite_execution concurrent_gate concurrent_link "
    "rewrite_tokenizer rewrite_history rewrite_quality rewrite_metrics checkpoint weight_files "
    "transition adaptation arch auxiliary hybrid_layout space planner trial"
).split()


def intake(src, dst, case, catalog, integration, source_id, target_id):
    roots = dict(source=src, target=dst)
    paths = roots
    if all(p.is_dir() for p in roots.values()) and not any(
        f.name.lower().endswith(
            (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".partial", ".incomplete")
        )
        for p in roots.values()
        for f in p.iterdir()
    ):
        # Index-only directories are useful even before transfer. Never downgrade a
        # partial transfer, or an explicitly submitted reviewed pair, to full evidence.
        paths = {k: p / "config.json" for k, p in roots.items()}
    entry = None
    ids = dict(source_id=source_id, target_id=target_id)
    if case is not None:
        entry = switch_transition.assess(
            case,
            src,
            dst,
            catalog,
            integration=inventory._local(integration) if integration is not None else None,
        )
        if "checkpoints" in entry:
            manifests = {k: entry["checkpoints"][k] for k in roots}
            return inventory._describe(roots, manifests, **ids), entry
    pair = inventory.intake(paths["source"], paths["target"], **ids)
    if paths is not roots:
        pair["metadata_directories"] = True
    return pair, entry


def is_large(pair):
    return pair.get("metadata_directories") or any(
        a["model_type"] == "qwen3_5" for a in pair["architectures"].values()
    )


def _encode(roots, pair):
    import switch_large_tokens

    rows, tokens = {}, {}
    prompts = dataset.corpus()
    for role, side in prep.SIDES.items():
        path = roots[side]
        arch = pair["architectures"][side]
        cfg = inventory._metadata(path / "config.json" if path.is_dir() else path, arch)
        text = cfg.get("text_config", cfg)
        shared = text.get("bos_token_id") is not None and text["bos_token_id"] == text.get(
            "eos_token_id"
        )
        if not path.is_dir() or not (path / "tokenizer.json").exists():
            rows[side] = dict(status="missing", shared_bos_eos=shared)
            continue
        try:
            tok = switch_large_tokens.inspect(path, prompts)
        except (ValueError, OSError):
            rows[side] = dict(
                status="review_stop_contract" if shared else "review_tokenizer",
                shared_bos_eos=shared,
            )
            continue
        require(tok["config_sha256"] == arch["sha256"], "changed tokenizer config")
        if pair.get("manifests"):
            require(
                pair["manifests"][side]["tokenizer_bundle_sha256"]
                == tok["tokenizer_bundle_sha256"],
                "different tokenization from weight inventory",
            )
        tokens[role] = tok
        rows[side] = dict(
            status="encoded",
            shared_bos_eos=shared,
            stop_contract=tok.get("stop_contract"),
            **prep.describe(tok),
        )
    return dict(status="encoded" if len(tokens) == 2 else "review_tokenizer", **rows), tokens


def _reference(pair, roots, case, entry):
    options = json.loads(CATALOG.read_bytes())
    match = all(pair["architectures"][k]["sha256"] == options[k + "_sha256"] for k in roots)
    archive = None
    if match:
        import switch_reviewed_history

        archive = switch_reviewed_history.audit()
        if case is None:
            # This catalog is scoped strictly to the two raw configs. The historical
            # index in the template does not identify any submitted checkpoint.
            configs = [p / "config.json" if p.is_dir() else p for p in roots.values()]
            template = json.loads(search.TEMPLATE.read_bytes())
            entry = switch_transition.assess(template, *configs, options)
            require(entry.get("identity_scope") == "config_only", "different historical catalog")
    return archive, entry


def _action(pair, layouts, tokenizer, entry, result):
    if entry and entry["action"] == "reject":
        return "reject"
    if any(row["status"] == "index_mismatch" for row in layouts.values()):
        return "review_index"
    if not pair.get("manifests"):
        return "need_checkpoints"
    pinned = entry and entry.get("identity_scope") == "pinned_files"
    if pinned and entry["action"] != "profile_and_tune":
        return entry["action"]
    if not pinned and pair["layout_gaps"]:
        return "review_checkpoint"
    if tokenizer["status"] != "encoded":
        if any(tokenizer[k]["status"] == "review_stop_contract" for k in inventory.SIDES):
            return "review_stop_contract"
        return "review_tokenizer"
    if not pinned:
        return "review_tokenizer" if pair["tokenizer_changed"] else pair["action"]
    if not result["plan"]:
        if result["ranking"]:
            return (
                "review_ranked_experiment" if result["ranking"]["next_request"] else "review_tuning"
            )
        return "need_engine_plan"
    perf, quality = result["performance"], result["quality"]
    if quality["veto"]:
        return "quality_veto"
    if not perf["passed"]:
        return dict(
            missing="need_performance_receipts",
            needs_old_best="need_old_best",
            regression="performance_veto",
        ).get(perf["status"], "review_performance")
    if gate.requested(result["plan"]):
        reason = gate.action(result.get("concurrent"))
        if reason:
            return reason
    if not quality["passed"]:
        return "need_quality" if quality["status"] == "missing" else "review_quality"
    return "review_engine_candidate"


def run(src, dst, folder, pair, case, catalog, entry, bundle, pin, replay, *, inspect_only=False):
    roots = dict(source=src, target=dst)
    doc = evidence.read(bundle, pin) if bundle is not None else None
    layouts = {k: layout.inspect(p) for k, p in roots.items()}
    for k, item in layouts.items():
        require(
            item["config_sha256"] == pair["architectures"][k]["sha256"], "different layout config"
        )
    archive, entry = _reference(pair, roots, case, entry)
    tokenizer, tokens = _encode(roots, pair)
    manifests = pair.get("manifests", {})
    screen = search.search(
        None if entry and entry["action"] == "reject" else case,
        pair["architectures"]["target"],
        layouts["target"],
        manifests.get("target"),
        tokens.get("new"),
    )
    if doc is not None:
        require(
            not any(item["status"] == "index_mismatch" for item in layouts.values()),
            "index inconsistent with the proposed layout",
        )
    result = evidence.evaluate(doc, case, catalog, entry, roots, tokens)
    context = dict(
        schema="switch-large-context/v1",
        configs={k: item["config_sha256"] for k, item in layouts.items()},
        inventory_sha256=digest(manifests),
        tokens_sha256=digest(tokens),
        dataset_sha256=dataset.SHA256,
        case_sha256=digest(case),
        catalog_sha256=digest(catalog),
        admission_sha256=entry.get("admission_sha256") if entry else None,
        scripts={k: script_id("switch_" + k + ".py") for k in SCRIPTS},
    )
    facts = dict(
        context=context,
        scope="large_offline",
        intake=pair,
        layouts=layouts,
        transition=entry,
        tokenizer=tokenizer,
        search=screen,
        rehearsal=evidence.draft(pair, case, catalog, entry, tokens, result["ranking"])
        if result["plan"] is None
        else None,
        archive=archive,
        evidence_sha256=pin,
        action=_action(pair, layouts, tokenizer, entry, result),
        operator_generated=False,
        runtime_modified=False,
        service_training=False,
        device_requested=False,
        deployment_permitted=False,
        **result,
    )
    return feedback.ledger(folder, facts, replay, inspect_only=inspect_only)


def summary(stored):
    facts, decision = (stored["record"][k] for k in ("facts", "decision"))
    entry, pair, screen = facts["transition"] or {}, facts["intake"], facts["search"]
    perf, quality = facts["performance"], facts["quality"]
    return dict(
        scope=facts["scope"],
        action=decision["action"],
        selected=None,
        receipt_sha256=stored["sha256"],
        context_sha256=digest(facts["context"]),
        previous_runs=decision["previous_runs"],
        intake=pair["action"],
        changed=pair["changed"],
        layouts={
            k: dict(
                status=v["status"],
                estimated_parameters=v.get("estimated_parameters"),
                actual_parameters=pair.get("manifests", {}).get(k, {}).get("parameter_count"),
                shared_bos_eos=facts["tokenizer"][k]["shared_bos_eos"],
            )
            for k, v in facts["layouts"].items()
        },
        weights_checked=bool(pair.get("manifests")),
        transition=entry.get("action"),
        identity_scope=entry.get("identity_scope", pair["identity_scope"]),
        cover=[opt["name"] for opt in entry.get("selected", [])],
        tokenizer=facts["tokenizer"]["status"],
        capacity=dict(
            status=screen["status"],
            evaluated=screen["evaluated"],
            candidates=len(screen["candidates"]),
            available=len(decision["available_configs"]),
            workload=screen.get("assumptions", {}).get("workload"),
            baseline_peak_gib=(screen.get("baseline_estimate") or {}).get("peak_gib"),
        ),
        dominant=(facts["ranking"] or {}).get("dominant"),
        performance=perf["status"],
        quality=quality["status"],
        fixed_batch_matrix=perf["fixed_batch_matrix"],
        plan_sha256=digest(facts["plan"]) if facts["plan"] else None,
        quality_contract_sha256=facts.get("quality_contract_sha256"),
        arms=None,
        performance_evidence=perf["observation"] is not None,
        quality_evidence=bool(quality["comparisons"]),
        service_training=False,
        device_requested=False,
        deployment_permitted=False,
    )
