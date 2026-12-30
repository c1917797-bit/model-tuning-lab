"""Rebuild fixed-width and quality evidence against the current local model pair."""

from copy import deepcopy
import hashlib
import json

import switch_checkpoint
import switch_concurrent_gate as gate
import switch_large_metrics as metrics
import switch_large_quality as quality
from switch_pair_intake import _local
import switch_query_rewrite as workload
from switch_rewrite_execution import coordinated
import switch_rewrite_preflight as prep
from switch_trial import digest, require

SCHEMA = "switch-large-evidence/v1"


def read(path, sha256):
    raw = _local(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha256, "different evidence file")
    doc = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=switch_checkpoint._unique)
    digest(doc)
    require(
        type(doc) is dict
        and doc.get("schema") == SCHEMA
        and doc.keys()
        <= {
            "schema",
            "arms",
            "profiles",
            "receipts",
            "accounting",
            "concurrent_proof",
            "replica_activations",
            "freeze_quality",
            "quality",
            "tuning",
        }
        and ("tuning" in doc or "arms" in doc)
        and ("arms" in doc or doc.keys() == {"schema", "tuning"}),
        "expected the pinned engine inputs or tuning request, never a saved verdict",
    )
    return doc


def first_replica_section(plan):
    """Target replicas run from the start. Incumbent-only proofs start at comparison."""
    roles = coordinated(plan)
    if "new_optimized" in roles:
        return 0
    return 2 if "old_best" in roles else 4


def verify_replicas(plan, doc):
    """Reconstruct each paid benchmark section, including a front-only export."""
    first = first_replica_section(plan)
    count = len(doc.get("receipts", []))
    required = count > first
    require(("replica_activations" in doc) == required, "missing or unexpected replica activations")
    if not required:
        return
    import switch_large_cycle as cycle

    events = doc["replica_activations"]
    receipts, account = doc["receipts"], doc["accounting"]
    final = account["task_manifest"]
    ledger = account["ledger"]
    require(
        type(events) is list
        and count in (2, 4)
        and len(events) == count - first
        and len(ledger["leases"]) == count
        and ledger["receipts_sha256"] == digest(list(map(digest, receipts)))
        and len(final["leases"]) >= count
        and digest(final) == account["task_sha256"]
        and final["ledger_sha256"] == digest(ledger)
        and final["plan_sha256"] == digest(plan)
        and all(r["purpose"] == "benchmark" for r in final["leases"][-count:]),
        "unbound replica cycle ledger",
    )
    seen = set()
    common = None
    for i, section in enumerate(events, first):
        baseline = "new_native" if i < 2 else "old_best"
        require(
            type(section) is list
            and {e["name"] for e in section} == {baseline, "new_optimized"}
            and receipts[i]["section"] == cycle.budget.STEPS[i][1],
            "wrong replica benchmark section or roles",
        )
        prefix = dict(
            ledger,
            leases=ledger["leases"][:i],
            receipts_sha256=digest(list(map(digest, receipts[:i]))),
        )
        manifest = dict(
            final, leases=final["leases"][: i - count], ledger_sha256=digest(prefix) if i else None
        )
        task = digest(manifest)
        owner = cycle._activations(plan, receipts[i], section, task, seen, manifest=manifest)
        cycle._replica_release(owner, receipts[i], section, task, ledger["leases"][i])
        request = next(e["replica_binding"]["request"] for e in section if "replica_binding" in e)
        key = digest(
            [owner["grant_sha256"], request["old_best_sha256"], request["receipts_sha256"]]
        )
        require(
            request["section"] == list(cycle.budget.STEPS[i]) and common in (None, key),
            "changed incumbent, screen or grant across replica sections",
        )
        common = key


def draft(pair, case, catalog, entry, tokens, ranking):
    """Fill all known identities and the actual schedule. Leave absent attestations empty."""
    admitted = (
        entry
        and entry.get("identity_scope") == "pinned_files"
        and entry.get("action") == "profile_and_tune"
    )
    native = case["baseline"] if admitted else None
    profiles = dict(
        new=case if admitted else None,
        old=None,
        configs=dict(new_native=native, old_best=None, new_optimized=None),
    )
    if admitted and "auxiliary_layouts" in catalog:
        profiles["auxiliary_layouts"] = catalog["auxiliary_layouts"]
    arms = {}
    for name, role in prep.ROLES.items():
        ref = pair.get("manifests", {}).get(prep.SIDES[role], {})
        tok = tokens.get(role, {})
        arm = arms[name] = dict(
            model_sha256=ref.get("weights_sha256"),
            tokenizer_sha256=ref.get("tokenizer_bundle_sha256", tok.get("tokenizer_bundle_sha256")),
            runtime_sha256=None,
            hardware_sha256=None,
            devices=None,
        )
        if "stop_contract" in tok:
            arm["stop_contract"] = tok["stop_contract"]
        if native:
            arm["devices"] = native["tp"] * native["pp"] * native["dp"]
            if name == "new_native":
                arm["runtime_sha256"] = entry.get("integration", {}).get("runtime_sha256")
    design = workload._workload(workload.corpus())
    require(
        digest(design) == pair["fixed_batch_benchmark"]["workload_sha256"],
        "changed fixed batch design",
    )
    return dict(
        design=design,
        repeats=3,
        warmups=1,
        max_tokens=case.get("max_tokens", 512) if case else 512,
        template=dict(schema=SCHEMA, profiles=profiles, arms=arms),
        ranking_sha256=digest(ranking) if ranking else None,
        engine_inputs_checked=False,
    )


def _screened(result, plan):
    """If supplied together, a profile and an engine comparison must describe the same change."""
    rank = result["ranking"]
    if rank is None:
        return
    require(
        not rank["synthetic_trace"]
        and rank["observations"]
        and rank["requests"]
        and not rank["observations"][-1]["hard_failures"],
        "need a screened non-synthetic treatment",
    )
    profiles = plan["preflight"]["profiles"]
    case, cfg = prep._layout(profiles, "new_optimized")
    request = rank["requests"][-1]
    require(
        digest(request["treatment"]) == digest(cfg)
        and request.get("chunked_prefill", True) == case.get("chunked_prefill", True),
        "different ranked treatment",
    )
    if rank["profile_binding"] == "capture":
        require(
            rank["policy"]["runtime_sha256"] == plan["arms"]["new_native"]["runtime_sha256"],
            "different profiled runtime",
        )


def _plan(doc, case, catalog, entry, roots, tokens):
    profiles = deepcopy(doc["profiles"])
    base = workload.plan(doc["arms"], max_tokens=case.get("max_tokens", 512))
    require(digest(profiles["new"]) == digest(case), "different target case")
    require(
        digest(profiles.get("auxiliary_layouts", {}))
        == digest(catalog.get("auxiliary_layouts", {})),
        "different reviewed layout",
    )
    for role, side in prep.SIDES.items():
        prep._config(roots[side], profiles[role])
        model = profiles[role]["model"]
        ref = case["checkpoints"][side]
        require(
            model["name"] == ref["name"]
            and model.get("revision", ref["revision"]) == ref["revision"],
            "different model identity",
        )
    for name, role in prep.ROLES.items():
        arm = base["arms"][name]
        layout, cfg = prep._layout(profiles, name)
        if name != "new_optimized":
            require(
                digest(cfg) == digest(layout["baseline"])
                and layout.get("chunked_prefill", True)
                == profiles[role].get("chunked_prefill", True),
                "changed native or old control",
            )
        if "stop_contract" in tokens[role] or "stop_contract" in arm:
            require(
                "stop_contract" in tokens[role]
                and digest(arm.get("stop_contract")) == digest(tokens[role]["stop_contract"]),
                "different explicit generation stop contract",
            )
        if name == "new_native" and "integration" in entry:
            require(
                arm["runtime_sha256"] == entry["integration"]["runtime_sha256"],
                "different integrated baseline runtime",
            )
    manifests = {side: entry["checkpoints"][side] for side in prep.SIDES.values()}
    plan = dict(base, preflight=prep._build(base, profiles, tokens, manifests))
    prep.check(plan, execution=True)
    return plan


def evaluate(doc, case, catalog, entry, roots, tokens):
    result = dict(
        plan=None,
        performance=metrics.assess(None, None, None),
        quality=quality.assess(None, None),
        ranking=None,
    )
    if doc is None:
        return result
    require(
        entry is not None
        and entry.get("action") == "profile_and_tune"
        and entry.get("identity_scope") == "pinned_files"
        and "checkpoints" in entry
        and not case.get("synthetic")
        and not case.get("fixture")
        and not entry.get("integration_gaps")
        and not entry["checkpoints"].get("layout_gaps"),
        "engine evidence requires an admitted local checkpoint pair",
    )
    if "tuning" in doc:
        import switch_large_rank

        tuning = doc["tuning"]
        require(
            type(tuning) is dict
            and "profile_dir" in tuning
            and tuning.keys()
            <= {"profile_dir", "events", "model", "policy", "receipts", "after", "after_events"},
            "unexpected joint tuning inputs",
        )
        args = {
            k: _local(v) if k in {"profile_dir", "events", "model", "after", "after_events"} else v
            for k, v in tuning.items()
        }
        result["ranking"] = switch_large_rank.rank(case, entry, **args)
    if "arms" not in doc:
        return result
    require(set(tokens) == set(prep.SIDES), "need both verified tokenizers")
    plan = result["plan"] = _plan(doc, case, catalog, entry, roots, tokens)
    _screened(result, plan)
    verify_replicas(plan, doc)
    if "receipts" in doc or "accounting" in doc:
        require(doc.get("receipts") and doc.get("accounting"), "incomplete performance evidence")
        result["performance"] = metrics.assess(plan, doc["receipts"], doc["accounting"])
    if "concurrent_proof" in doc:
        require(result["performance"]["passed"], "service requires a completed fixed task")
        proof = doc["concurrent_proof"]
        service = gate.bind(result, doc["accounting"], proof)
        require(service["status"] != "pending", "partial service cannot be archived")
        result["concurrent_link"] = dict(proof=proof, manifest=doc["accounting"]["task_manifest"])
    require(
        not ("freeze_quality" in doc and "quality" in doc),
        "freeze the quality contract before evaluation",
    )
    for name in ("freeze_quality", "quality"):
        if name not in doc:
            continue
        require(
            not gate.requested(plan) or result.get("concurrent", {}).get("status") == "passed",
            "need_concurrent",
        )
        row = doc[name]
        for path in row["paths"].values():
            _local(path)
        observation = result["performance"]["observation"]
        require(observation is not None, "quality requires a replayed performance chain")
        if name == "freeze_quality":
            require(
                row.keys() <= {"spec", "paths", "sensitive_categories"}, "unexpected quality inputs"
            )
            contract = quality.freeze(plan, observation, **row)
            result.update(quality_contract=contract, quality_contract_sha256=digest(contract))
        else:
            result["quality"] = quality.assess(plan, observation, row)
    return result
