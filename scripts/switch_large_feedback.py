"""Private, pair-specific evidence ledger. Earlier results can withhold, never grant."""

import json

import switch_checkpoint
import switch_concurrent_gate as gate
from switch_trial import digest, require

SCHEMA = "switch-large-pair/v1"


def _feedback(facts):
    performance, quality = facts["performance"], facts["quality"]
    evaluated = performance["observation"] is not None
    if not evaluated:
        return None
    plan = facts["plan"]
    cfg = plan["preflight"]["profiles"]["configs"]["new_optimized"]
    service = gate.feedback(facts) if gate.requested(plan) else None
    hold = gate.action(service) if gate.requested(plan) else None
    row = dict(
        config_sha256=digest({k: v for k, v in cfg.items() if k != "chunked_prefill"}),
        runtime_sha256=plan["arms"]["new_optimized"]["runtime_sha256"],
        plan_sha256=digest(plan),
        task_sha256=performance["observation"]["task_sha256"],
        performance=performance["status"],
        quality=quality["status"],
        rates=performance["checks"],
        reasons=performance["reasons"],
        veto=performance["veto"] or quality["veto"] or hold == "concurrent_veto",
        review_candidate=performance["passed"] and quality["passed"] and hold is None,
    )
    if service:
        row.update(
            concurrent_sha256=digest(service),
            concurrent_status=service["status"],
            concurrent_failure=service["failure"],
            concurrent_card_ns=service["settled_card_ns"],
            concurrent_rates=[
                dict(
                    control=p["control"],
                    concurrency=p["concurrency"],
                    ratios=p["comparison"]["candidate_over_control"],
                    reasons=p["comparison"]["reasons"],
                )
                for p in service["comparisons"]
            ],
        )
    return row


def _decision(facts, history):
    blocked, positive, prior_tasks = set(), set(), set()
    for entry in history:
        if entry is not None:
            prior_tasks.add(entry["task_sha256"])
            if entry["veto"]:
                blocked.add(entry["config_sha256"])
            elif entry["review_candidate"]:
                positive.add(entry["config_sha256"])
    action = facts["action"]
    feedback = _feedback(facts)
    same_task = feedback is not None and feedback["task_sha256"] in prior_tasks
    if feedback and feedback["veto"]:
        blocked.add(feedback["config_sha256"])
    plan = facts.get("plan")
    if plan:
        if action in (
            "need_quality",
            "review_quality",
            "review_engine_candidate",
        ) and gate.requested(plan):
            action = gate.action(facts.get("concurrent") if feedback else None) or action
        cfg = plan["preflight"]["profiles"]["configs"]["new_optimized"]
        if digest({k: v for k, v in cfg.items() if k != "chunked_prefill"}) in blocked and not (
            feedback and feedback["veto"]
        ):
            action = "review_previous_failure"
    offered = [digest(c) for c in facts["search"]["candidates"]]
    available = [k for k in offered if k not in blocked]
    # Do not silently substitute an unscored experiment for a withheld GP choice.
    rank = facts["ranking"]
    next_request = rank.get("next_request") if rank else None
    if next_request and digest(next_request["treatment"]) in blocked:
        next_request = None
        if action == "review_ranked_experiment":
            action = "review_previous_failure"
    return dict(
        action=action,
        selected=None,
        previous_runs=len(history),
        distinct_previous_tasks=len(prior_tasks),
        repeated_task=same_task,
        withheld_configs=sorted(blocked),
        previous_positive_configs=sorted(positive - blocked),
        available_configs=available,
        next_request=next_request,
        feedback=feedback,
        training_labels_used=0,
        deployment_permitted=False,
    )


def ledger(folder, facts, replay, *, inspect_only=False):
    context = digest(facts["context"])
    root = folder / context
    if inspect_only:
        require(replay is None and not root.is_symlink(), "invalid feedback lookup")
        if not root.exists():
            return _decision(facts, [])
    elif replay is None:
        root.mkdir(exist_ok=True, parents=True)
    require(root.is_dir() and not root.is_symlink(), "unknown large-model context")
    previous, history = None, []

    def make(row):
        return dict(
            schema=SCHEMA,
            previous=previous,
            sequence=len(history),
            facts=row,
            decision=_decision(row, history),
        )

    for i, path in enumerate(sorted(root.iterdir())):
        require(
            path.name == f"{i:08d}.json" and path.is_file() and not path.is_symlink(),
            "unexpected large-model record or missing prefix",
        )
        stored = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=switch_checkpoint._unique
        )
        row = stored["record"]["facts"]
        expected = make(row)
        pin = digest(expected)
        require(
            digest(row["context"]) == context
            and digest(stored) == digest(dict(record=expected, sha256=pin)),
            "changed large-model history or feedback",
        )
        same = digest(facts) == digest(row)
        if replay == pin:
            require(same, "different model, input, evidence or decision on replay")
            return stored
        previous = pin
        history.append(expected["decision"]["feedback"])
    require(replay is None, "unknown large-model replay digest")
    if inspect_only:
        return _decision(facts, history)
    if history and same:
        return stored
    record = make(facts)
    result = dict(record=record, sha256=digest(record))
    with (root / f"{len(history):08d}.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    return result
