"""Meter just the native/config comparison when the source has no previous winner."""

import switch_rewrite_cost as cost
from switch_rewrite_execution import CONTROL_STUDY as PURPOSE
from switch_trial import digest, require
from switch_tuning import bound_sha

PRICE = "switch-ascend-control-price/v1"
ARMS = (cost.metrics.CONTROL, cost.metrics.CANDIDATE)


def marked(plan):
    return plan["preflight"]["profiles"]["new"].get("control_study") == PURPOSE


def estimate(plan, price):
    """Reuse exact group accounting. No third-arm rates, credits or assumed measurements."""
    cost.prep.check(plan, execution=True)
    require(
        marked(plan)
        and plan["scope"] == "offline_engine"
        and plan["preflight"]["engine_inputs_checked"] is True
        and price.keys() == {"schema", "plan_sha256", "arms", "selection_sha256"}
        and price["schema"] == PRICE
        and price["plan_sha256"] == digest(plan)
        and bound_sha(price["selection_sha256"])
        and price["arms"].keys() == set(ARMS),
        "need the independently priced two-arm control study",
    )
    p = plan["preflight"]
    bindings = {}
    for name in ARMS:
        item, arm = price["arms"][name], plan["arms"][name]
        model, cfg = cost.prep._layout(p["profiles"], name)
        require(
            item.keys() == {"arm_sha256", "settings_sha256", "batches"}
            and item["arm_sha256"] == digest(arm)
            and item["settings_sha256"]
            == p["settings_sha256"][name]
            == cost.prep.settings(cfg, model.get("chunked_prefill", True))
            and arm["devices"] == cfg["tp"] * cfg["pp"] * cfg["dp"]
            and not cfg["prefix_cache"]
            and type(item["batches"]) is list
            and len(item["batches"]) == len(cost.metrics.WIDTHS),
            "different control rates, resources or settings",
        )
        for width, rate in zip(cost.metrics.WIDTHS, item["batches"]):
            cost._rate(rate, width, cfg["mtp"])
        bindings[name] = (
            arm["devices"],
            cfg["mtp"],
            p["tokens"]["new"]["requests"],
            item["batches"],
        )

    batches = []
    for i, width in enumerate(cost.metrics.WIDTHS):
        front = {s: cost._pair(plan, bindings, ARMS[0], s, i) for s in cost._SECTIONS}
        batches.append(
            dict(
                batch=width,
                stages=dict(front=front),
                total_ns=sum(item["total_ns"] for item in front.values()),
            )
        )
    # The task prefix ledger always uses four positions. No comparison can be issued.
    amounts = {s: sum(b["stages"]["front"][s]["total_ns"] for b in batches) for s in cost._SECTIONS}
    return dict(
        schema="switch-ascend-control-cost/v1",
        scope="offline_estimate",
        unit="card_ns",
        plan_sha256=digest(plan),
        price_sha256=digest(price),
        batches=batches,
        stage_ns=dict(front=amounts, comparison=dict.fromkeys(cost._SECTIONS, 0)),
        total_ns=sum(amounts.values()),
        timing_measured=False,
        device_requested=False,
        deployment_permitted=False,
    )
