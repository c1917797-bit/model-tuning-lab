"""Rebuild local engine quotes and the selected job before one authorized dispatch."""

from copy import deepcopy

import switch_cycle_veto as veto
import switch_large_evidence as evidence
import switch_large_pair as pair
import switch_large_rank as ranking
from switch_memory import require_service_data
import switch_rewrite_budget as budget
import switch_rewrite_engine as engine
from switch_trial import digest, require
from switch_tuning import bound_sha


SCHEMA = "switch-large-dispatch/v1"


def _admit(roots, case, catalog, integration):
    refs = case["checkpoints"]
    ids = [(refs[k]["name"], refs[k]["revision"]) for k in ("source", "target")]
    inventory, entry = pair.intake(
        roots["source"], roots["target"], case, catalog, integration, *ids
    )
    ranking._admitted(case, entry)
    require(
        entry["identity_scope"] == "pinned_files"
        and not entry["checkpoints"].get("layout_gaps")
        and entry.get("integration", {}).get("scope", "service") == "service",
        "need the reviewed checkpoint pair and an engine-compatible implementation",
    )
    return inventory, entry


def _quote(template, candidate, review, case, catalog, entry, roots, tokens):
    doc = deepcopy(template)
    profiles = doc["profiles"]
    old = profiles["old"] = review["old"]
    configs = profiles["configs"]
    configs.update(old_best=old["baseline"], new_optimized=candidate["config"])
    require(digest(configs["new_native"]) != digest(candidate["config"]), "unchanged treatment")
    rows = dict(
        old_best=review["old_best"], new_native=review["new_native"], new_optimized=candidate
    )
    for arm, spec in doc["arms"].items():
        cfg = configs[arm]
        fields = {"runtime_sha256", "batches"}
        if arm == "new_optimized":
            fields.add("config")
        if arm == "old_best":
            fields.add("evidence_sha256")
        require(rows[arm].keys() == fields, "unexpected reviewed runtime or rates")
        spec.update(
            hardware_sha256=review["hardware_sha256"],
            runtime_sha256=rows[arm]["runtime_sha256"],
            devices=cfg["tp"] * cfg["dp"] * cfg["pp"],
        )
    plan = evidence.evaluate(doc, case, catalog, entry, roots, tokens)["plan"]
    price = dict(
        schema=budget.cost.PRICE,
        plan_sha256=digest(plan),
        arms={
            name: dict(
                arm_sha256=digest(spec),
                settings_sha256=plan["preflight"]["settings_sha256"][name],
                batches=rows[name]["batches"],
            )
            for name, spec in plan["arms"].items()
        },
    )
    return dict(plan=plan, price=price)


def prepare(source, target, case, catalog, *, review, review_sha256, integration=None):
    """Pre-price reviewed candidates only. A digest is not a grant or proof of optimality."""
    require(
        type(review) is dict
        and bound_sha(review_sha256)
        and digest(review) == review_sha256
        and review.get("schema") == SCHEMA
        and review.get("scope") == "offline_engine"
        and review["case_sha256"] == digest(case)
        and review["catalog_sha256"] == digest(catalog)
        and review.keys()
        == {
            "schema",
            "scope",
            "case_sha256",
            "catalog_sha256",
            "workload_sha256",
            "hardware_sha256",
            "old",
            "old_best",
            "new_native",
            "candidates",
        }
        and bound_sha(review["old_best"].get("evidence_sha256"))
        and type(review["candidates"]) is list
        and 1 <= len(review["candidates"]) <= 129
        and not {budget.PIN, budget.funding.PIN, budget.separation.PIN}.intersection(case),
        "need independently reviewed engine inputs, old-best evidence and the unpriced base case",
    )
    review = deepcopy(review)
    for profile in (case, review["old"]):
        require_service_data(profile["hardware"], profile["model"])
        require(
            profile.get("scope") not in ("fixture", "cpu_diagnostic")
            and not any(profile.get(k) for k in ("synthetic", "fixture", "simulated", "demo")),
            "expected an engine baseline, not a CPU result",
        )
        require(
            all(
                item["runtime_sha256"] != digest(["unbound", profile["hardware"]])
                for item in (review["old_best"], review["new_native"], *review["candidates"])
            ),
            "unbound diagnostic runtime",
        )
    roots = dict(source=pair.inventory._local(source), target=pair.inventory._local(target))
    inventory, entry = _admit(roots, case, catalog, integration)
    require(
        review["workload_sha256"] == inventory["fixed_batch_benchmark"]["workload_sha256"],
        "different reviewed workload",
    )
    state, tokens = pair._encode(roots, inventory)
    require(state["status"] == "encoded", "missing tokenizer or stop contract")
    template = evidence.draft(inventory, case, catalog, entry, tokens, None)["template"]
    for role, side in pair.prep.SIDES.items():
        layout = pair.layout.inspect(roots[side])
        require(layout["status"] != "index_mismatch", "checkpoint layout mismatch")
        if inventory["architectures"][side]["model_type"] == "qwen3_5":
            profile = case if role == "new" else review["old"]
            screen = pair.search.search(
                profile,
                inventory["architectures"][side],
                layout,
                inventory["manifests"][side],
                tokens[role],
                fixed_arm="new_optimized" if role == "new" else "old_best",
            )
            require(
                (screen["baseline_estimate"] or {}).get("feasible") is True,
                "unverified or infeasible large baseline",
            )
            if role == "new":
                accepted = {digest(c) for c in screen["candidates"]}
                # External DP has its own cap. DP1 alternatives must still come
                # from the ordinary frontier checked before selecting replicas.
                if (
                    profile.get("target_replicas") is True
                    and screen["fixed_batches"].get("round_robin_arm") == "new_optimized"
                    and any(c["config"]["dp"] == 1 for c in review["candidates"])
                ):
                    ordinary = dict(profile)
                    ordinary.pop("target_replicas")
                    standard = pair.search.search(
                        ordinary,
                        inventory["architectures"][side],
                        layout,
                        inventory["manifests"][side],
                        tokens[role],
                    )
                    accepted.update(digest(c) for c in standard["candidates"] if c["dp"] == 1)
                keys = [digest(c["config"]) for c in review["candidates"]]
                require(
                    set(keys) <= accepted,
                    "treatment not in the checked large-model capacity set",
                )
                pair.search.reviewed_space(case, keys)
    entries = [
        _quote(template, candidate, review, case, catalog, entry, roots, tokens)
        for candidate in review["candidates"]
    ]
    reserves = budget.book(entries)
    return dict(
        screen_case=dict(case, rewrite_reserves_sha256=digest(reserves)),
        reserves=reserves,
        review_sha256=review_sha256,
        old_best_sha256=review["old_best"]["evidence_sha256"],
        device_requested=False,
        deployment_permitted=False,
    )


def _selected(job, rank):
    require(
        rank["action"] == "screening_pass"
        and rank["synthetic_trace"] is False
        and rank["profile_binding"] in ("capture", "rewrite")
        and rank["requests"]
        and rank["best_screened"]
        == rank["best_review_candidate"]
        == rank["requests"][-1]["candidate"],
        "need a non-synthetic, bound and calibrated screening winner",
    )
    decision = {key: rank[key] for key in rank["joint_keys"]}
    require(digest(decision) == rank["result_sha256"], "changed joint decision")
    unbound = {digest(["unbound", item]) for item in job["screen_case"]["workloads"]}
    require(not unbound.intersection(rank["policy"]["references"]), "unbound diagnostic references")
    quote = rank["decision"]["rewrite_validation"]
    matches = [
        item
        for item in job["reserves"]["entries"]
        if item["price"]["plan_sha256"] == quote["plan_sha256"]
    ]
    require(len(matches) == 1, "no unique reviewed plan")
    plan, price = matches[0]["plan"], matches[0]["price"]
    evidence._screened({"ranking": rank}, plan)
    require(
        rank["policy"]["runtime_sha256"] == plan["arms"]["new_native"]["runtime_sha256"],
        "different screening runtime",
    )
    limit = quote["available_ns"]
    budget._handoff(decision, plan, price, budget.cost.estimate(plan, price), limit)
    return dict(plan=plan, price=price, limit_ns=limit, decision=decision)


def replay(
    source,
    target,
    case,
    catalog,
    *,
    review,
    review_sha256,
    tuning,
    integration=None,
    screen_integration=None,
    profile_sha256=None,
    screen_allocation=None,
    screen_allocation_sha256=None,
):
    """Reconstruct both admissions and the raw joint decision. Never accept a saved winner."""
    require(
        type(tuning) is dict
        and tuning.get("receipts")
        and "profile_dir" in tuning
        and tuning.keys()
        <= {"profile_dir", "events", "model", "policy", "receipts", "after", "after_events"},
        "require original profile and screening receipts",
    )
    job = prepare(
        source,
        target,
        case,
        catalog,
        review=review,
        review_sha256=review_sha256,
        integration=integration,
    )
    screen = job["screen_case"]
    if profile_sha256 is not None:
        require(bound_sha(profile_sha256), "invalid rewrite profile pin")
        screen[budget.separation.PIN] = profile_sha256
    if screen_allocation is not None:
        require(digest(screen_allocation) == screen_allocation_sha256, "changed screen allocation")
        screen[budget.funding.PIN] = digest(screen_allocation["header"])
    roots = dict(source=pair.inventory._local(source), target=pair.inventory._local(target))
    _, entry = _admit(roots, screen, catalog, screen_integration)
    veto.verify_dispatch(tuning, screen, review_sha256, job["reserves"]["quotes"])
    rank = ranking.rank(
        screen,
        entry,
        **tuning,
        rewrite_reserves=job["reserves"],
        screen_allocation=screen_allocation,
        screen_allocation_sha256=screen_allocation_sha256,
    )
    result = _selected(job, rank)
    if profile_sha256 is not None:
        result.update(
            diagnostic=ranking._input(tuning["profile_dir"], folder=True),
            diagnostic_sha256=profile_sha256,
            diagnostic_model=ranking._input(tuning["model"]) if tuning.get("model") else None,
        )
    return result


def collect_next(
    source,
    target,
    case,
    catalog,
    *,
    review,
    review_sha256,
    tuning,
    factory,
    audit,
    authorize,
    integration=None,
    screen_integration=None,
    profile_sha256=None,
    screen_allocation=None,
    screen_allocation_sha256=None,
    **inputs,
):
    """Only trusted host code supplies the authorizer, lifecycle auditor and inert factory."""
    require(
        callable(authorize)
        and callable(factory)
        and callable(audit)
        and inputs.keys()
        <= {
            "receipts",
            "ledger",
            "previous",
            "failures",
            "previous_failures",
            "previous_account",
            "task_manifest",
            "task_sha256",
            "screen_ledger",
            "timeout_s",
        }
        and bound_sha(inputs.get("task_sha256"))
        and inputs.get("screen_ledger")
        and digest(inputs.get("task_manifest")) == inputs["task_sha256"],
        "missing pinned task, trusted authorization or original settlement inputs",
    )
    payload = replay(
        source,
        target,
        case,
        catalog,
        review=review,
        review_sha256=review_sha256,
        tuning=tuning,
        integration=integration,
        screen_integration=screen_integration,
        profile_sha256=profile_sha256,
        screen_allocation=screen_allocation,
        screen_allocation_sha256=screen_allocation_sha256,
    )
    settlement = deepcopy(inputs)
    timeout = settlement.pop("timeout_s", 120)
    bill = budget.account(**payload, **settlement)
    require(bill["eligible_for_review"], "no approved affordable section")
    request = dict(
        review_sha256=review_sha256,
        old_best_sha256=review["old_best"]["evidence_sha256"],
        plan_sha256=bill["plan_sha256"],
        decision_sha256=bill["decision_sha256"],
        task_sha256=settlement["task_sha256"],
        section=bill["next_section"],
        budget_sha256=digest(bill),
        receipts_sha256=list(map(digest, tuning["receipts"])),
    )
    require(authorize(deepcopy(request)) == digest(request), "missing exact engine authorization")
    return engine.collect_next(
        factory=factory, audit=audit, **payload, **settlement, timeout_s=timeout
    )
