"""Reconcile a frozen quote with the already verified prefix. No repricing or refunds."""

import switch_rewrite_cost as cost
from switch_trial import require


def _cell(index, width, pair, activations):
    """Include every activation, warmups, scheduled padding and paid lease overhead."""
    arms = {}
    idle = spare = actual = 0
    for i, round_ in enumerate(pair["rounds"]):
        for name in round_["order"]:
            row = next(activations, None)
            require(
                row is not None
                and (row["receipt_index"], row["batch"], row["round"], row["arm"])
                == (index, width, i, name)
                and row["warmup"] == round_["warmup"],
                "rewrite variance activation order",
            )
            plan = pair["per_activation"][name]
            arm = arms.setdefault(
                name,
                dict(
                    input_tokens=0,
                    padding=0,
                    delta_ns=0,
                    group_delta_ns=0,
                    group_underestimated_ns=0,
                    group_overestimated_ns=0,
                ),
            )
            arm["input_tokens"] += plan["input_tokens"]
            arm["padding"] += plan["padding"]
            arm["delta_ns"] += row["card_ns"] - plan["total_ns"]
            # Group clocks exclude load, release, idle time and excess reserved cards.
            require(len(row["group_card_ns"]) == plan["groups"], "different rewrite group count")
            for paid, planned in zip(row["group_card_ns"], plan["group_card_ns"]):
                delta = paid - planned
                arm["group_delta_ns"] += delta
                arm["group_underestimated_ns"] += max(delta, 0)
                arm["group_overestimated_ns"] += max(-delta, 0)
            actual += row["card_ns"]
            idle += row["parts_card_ns"]["idle"]
            spare += row["parts_card_ns"]["spare"]
    return dict(
        batch=width,
        planned_ns=pair["total_ns"],
        actual_ns=actual,
        delta_ns=actual - pair["total_ns"],
        idle_ns=idle,
        spare_ns=spare,
        arms=arms,
    )


def _summary(cells):
    """Separate the two signs at the section × batch boundary before aggregation."""
    if not cells:
        return None
    return dict(
        planned_ns=sum(c["planned_ns"] for c in cells),
        actual_ns=sum(c["actual_ns"] for c in cells),
        delta_ns=sum(c["delta_ns"] for c in cells),
        underestimated_ns=sum(max(c["delta_ns"], 0) for c in cells),
        overestimated_ns=sum(max(-c["delta_ns"], 0) for c in cells),
        idle_ns=sum(c["idle_ns"] for c in cells),
        spare_ns=sum(c["spare_ns"] for c in cells),
    )


def audit(quote, used, failed):
    """Use only outputs of cost.estimate, usage.verify and abort._verified for this plan.

    A failed attempt can include several widths. Keep that lease at section level.
    No completed section means no observed price error, even when a failure was paid.
    """
    for data in (used, failed):
        if data is not None:
            require(data["plan_sha256"] == quote["plan_sha256"], "rewrite variance plan mismatch")
    receipts = used["receipts"] if used else []
    activations = iter(used["activations"] if used else ())
    losses = failed["attempts"] if failed else []
    steps, cells = [], []
    for stage, control in cost._STAGES:
        for section in cost._SECTIONS:
            index = len(steps)
            batches = None
            if index < len(receipts):
                row = receipts[index]
                batches = [
                    _cell(index, b["batch"], b["stages"][stage][section], activations)
                    for b in quote["batches"]
                ]
                require(
                    (row["control"], row["section"]) == (control, section)
                    and sum(b["actual_ns"] for b in batches) == row["card_ns"],
                    "rewrite variance section mismatch",
                )
                cells.extend(batches)
            steps.append(
                dict(
                    stage=stage,
                    section=section,
                    failure_ns=sum(f["card_ns"] for f in losses if f["step"] == index),
                    summary=_summary(batches),
                    batches=batches,
                )
            )
    lost = failed["total_ns"] if failed else 0
    paid = used["total_ns"] if used else 0
    require(
        len(receipts) <= len(steps)
        and next(activations, None) is None
        and sum(c["actual_ns"] for c in cells) == paid
        and sum(s["failure_ns"] for s in steps) == lost,
        "unreconciled rewrite variance",
    )
    return dict(
        schema="switch-rewrite-variance/v1",
        unit="card_ns",
        completed_sections=len(receipts),
        failure_ns=lost,
        paid_ns=paid + lost,
        paid_delta_ns=sum(c["delta_ns"] for c in cells) + lost,
        summary=_summary(cells),
        batches=[
            dict(batch=b["batch"], summary=_summary([c for c in cells if c["batch"] == b["batch"]]))
            for b in quote["batches"]
        ],
        steps=steps,
    )
