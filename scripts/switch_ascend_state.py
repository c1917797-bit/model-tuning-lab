"""Freeze local state probes for two service integration reviews. Never run a model."""

from copy import deepcopy

import switch_checkpoint as checkpoint
import switch_large_dispatch as dispatch
import switch_large_tokens as tokens
from switch_memory import require_service_data
import switch_rewrite_budget as budget
import switch_state_trace as trace
import switch_transition
from switch_trial import digest, require
from switch_tuning import bound_sha

SCHEMA = "switch-ascend-state/v1"
_PINS = {budget.PIN, budget.funding.PIN, budget.separation.PIN}


def _roots(source, target):
    return {
        k: dispatch.pair.inventory._local(v) for k, v in (("source", source), ("target", target))
    }


def _input(root, target, prompt_ids):
    """Use a verified prefix, with no truncation of the separate fixed benchmark."""
    checkpoint._inventory(root)
    files, hashes = checkpoint._read(root)
    cfg = files["config.json"]
    text = cfg.get("text_config", cfg)
    vocab = text["vocab_size"]
    if prompt_ids is None:
        key, prompt = next(iter(dispatch.pair.dataset.corpus().items()))
        checked = tokens.inspect(root, {key: prompt})
        require(
            checked["tokenizer_bundle_sha256"] == target["tokenizer_bundle_sha256"]
            and checked["config_sha256"] == hashes["config.json"],
            "different target tokenizer",
        )
        if "stop_contract" in checked:
            encoder = tokens.encoder(root)
        else:
            encoder = tokens.native._encoder(files, text, vocab)[0]
        ids = encoder.encode(prompt, add_special_tokens=False).ids
        require(
            digest(ids) == checked["requests"][key]["input_ids_sha256"], "prompt encoding drift"
        )
        prompt_ids = ids[:32]
    else:
        _, ids = checkpoint._tokenizer(files, text, vocab)
        require(
            type(prompt_ids) is list
            and 1 <= len(prompt_ids) <= 512
            and all(type(i) is int and 0 <= i < vocab and i in ids for i in prompt_ids),
            "invalid target probe IDs",
        )
    require(checkpoint._read(root)[1] == hashes, "changed target metadata")
    return list(prompt_ids), vocab


def _freeze(root, case, prompt_ids, decode_steps, repeats):
    target = case["checkpoints"]["target"]
    ids, vocab = _input(root, target, prompt_ids)
    spec = dict(
        input_sha256=digest(ids),
        prompt_tokens=len(ids),
        weights_sha256=target["weights_sha256"],
        vocab_size=vocab,
        decode_steps=decode_steps,
        repeats=repeats,
    )
    require(digest(case.get("state_probe", spec)) == digest(spec), "changed frozen probe")
    case["state_probe"] = spec
    layout = checkpoint.inspect_config(root)["layer_types"]
    return ids, trace.freeze(case, layout)


def _ticket(roots, case, catalog, prompt_ids, phase, decode_steps, repeats, runtime=None):
    case, catalog = deepcopy((case, catalog))
    require_service_data(case)
    ids, frozen = _freeze(roots["target"], case, prompt_ids, decode_steps, repeats)
    # assess checks all local shards, both tokenizer pins and auxiliary branch reviews.
    entry = switch_transition.assess(case, roots["source"], roots["target"], catalog)
    require(entry["action"] != "reject", entry.get("reason", "rejected model pair"))
    require(entry.get("identity_scope") == "pinned_files", "missing pair pins")
    work = entry.get("integration_request")
    action = entry["action"]
    if work is not None:
        require(
            action == "review_integration"
            and work["state_probe"] == frozen
            and work["case_sha256"] == digest(case)
            and entry["request_sha256"] == digest(work),
            "inconsistent integration request",
        )
        if not work["resumable"]:
            action = "review_implementation"
    return dict(
        schema=SCHEMA,
        phase=phase,
        action=action,
        reason=entry["reason"],
        case=case,
        catalog=catalog,
        prompt_ids=ids,
        state_probe=case["state_probe"],
        integration_request=work,
        request_sha256=digest(work) if work is not None else None,
        expected_runtime_sha256=runtime,
        layout_gaps=entry.get("layout_gaps", {}),
        required_scope="service" if work is not None else None,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


def prepare(source, target, case, catalog, *, prompt_ids=None, decode_steps=3, repeats=3):
    """Freeze the unpriced case before the review digest or price book exists."""
    require(not _PINS.intersection(case), "expected an unpriced quote case")
    return _ticket(
        _roots(source, target), case, catalog, prompt_ids, "quote", decode_steps, repeats
    )


def screen(
    source,
    target,
    case,
    catalog,
    *,
    review,
    review_sha256,
    integration,
    allocation,
    prompt_ids=None,
):
    """Rebuild the second exact case from the quote and an initial scheduler allocation."""
    require("state_probe" in case, "need the frozen quote case")
    require_service_data(case)
    spec = case["state_probe"]
    job = dispatch.prepare(
        source,
        target,
        case,
        catalog,
        review=review,
        review_sha256=review_sha256,
        integration=integration,
    )
    if callable(allocation):
        allocation = allocation(deepcopy(job["reserves"]))
    data, pin = allocation
    require(
        digest(data) == pin and data["leases"] == [] and data["screen_failures"] == [],
        "expected the pinned, empty initial allocation",
    )
    staged = dict(job["screen_case"])
    staged[budget.funding.PIN] = digest(data["header"])
    budget.funding.start(staged, job["reserves"], [], data, pin, None, None)
    return _ticket(
        _roots(source, target),
        staged,
        catalog,
        prompt_ids,
        "screen",
        spec["decode_steps"],
        spec["repeats"],
        review["new_native"]["runtime_sha256"],
    )


def verify(source, target, ticket, *, ticket_sha256, integration, runtime_sha256):
    """Reopen local files and the independent review for the externally pinned ticket."""
    require(
        bound_sha(ticket_sha256)
        and digest(ticket) == ticket_sha256
        and ticket["schema"] == SCHEMA
        and ticket["action"] == "review_integration"
        and ticket["required_scope"] == "service"
        and ticket["service_evidence"] is False
        and ticket["device_requested"] is False
        and ticket["deployment_permitted"] is False
        and ticket["phase"] in ("quote", "screen")
        and bound_sha(runtime_sha256),
        "need the pinned service integration request",
    )
    case, work = ticket["case"], ticket["integration_request"]
    require_service_data(case)
    staged = ticket["phase"] == "screen"
    require(
        _PINS.intersection(case) == ({budget.PIN, budget.funding.PIN} if staged else set())
        and ticket["expected_runtime_sha256"] == (runtime_sha256 if staged else None)
        and work["resumable"] is True
        and digest(work) == ticket["request_sha256"]
        and digest(case) == work["case_sha256"]
        and digest(ticket["state_probe"]) == digest(case["state_probe"]),
        "changed phase, probe, runtime or work order",
    )
    roots = _roots(source, target)
    spec = case["state_probe"]
    _, frozen = _freeze(
        roots["target"], deepcopy(case), ticket["prompt_ids"], spec["decode_steps"], spec["repeats"]
    )
    require(digest(frozen) == digest(work["state_probe"]), "changed probe layout")
    # dispatch._admit replays adaptation.verify, including per-step logical states,
    # distinct run IDs, source checks, reviewer identity, scope and review expiry.
    _, entry = dispatch._admit(roots, case, ticket["catalog"], integration)
    proof = entry.get("integration", {})
    require(
        entry["request_sha256"] == ticket["request_sha256"]
        and proof.get("scope") == "service"
        and proof["runtime_sha256"] == runtime_sha256,
        "different service request or runtime",
    )
    return dict(
        phase=ticket["phase"],
        ticket_sha256=ticket_sha256,
        request_sha256=entry["request_sha256"],
        integration=proof,
        device_requested=False,
        deployment_permitted=False,
    )
