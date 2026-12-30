"""Reconcile a priced joint screen after switch_joint_evidence.verify, never bill a lease."""

from fractions import Fraction
import math
import sys

import switch_joint_contract as contract
import switch_hypic_mix as mix
from switch_trial import digest, require


def _quantity(value):
    require(
        type(value) in (int, float) and 0 <= value <= sys.float_info.max,
        "expected finite nonnegative time",
    )
    return Fraction(str(value))


def ceil_ns(seconds):
    """Round a nonnegative JSON number of seconds upward to integer nanoseconds."""
    return math.ceil(_quantity(seconds) * 10**9)


def quote_ns(item):
    """Prefer the integer computed from the original rates, retaining legacy quotes."""
    require(isinstance(item, dict), "expected priced screen candidate")
    seconds = item.get("card_seconds")
    display = _quantity(seconds)
    require(display > 0, "invalid screen quote")
    estimate = math.ceil(display * 10**9)
    if "screen_quote_ns" not in item:
        return estimate
    exact = item["screen_quote_ns"]
    require(type(exact) is int and exact > 0, "invalid integer screen quote")
    if exact != estimate:
        # A rounded float may represent an exact cost just across an ns
        # boundary. Bound that ambiguity by half an ulp, not a relative epsilon.
        center = Fraction(seconds)
        radius = Fraction(math.ulp(seconds)) / 2 if type(seconds) is float else 0
        require(
            (center - radius) * 10**9 <= exact < (center + radius) * 10**9 + 1,
            "integer screen quote disagrees with seconds",
        )
    return exact


def _window(case, index, requests):
    """Milliseconds from the arm clock's origin to the latest completion."""
    mix = case.get("traffic")
    if mix is None:
        require(len(requests) == case["workloads"][index]["batch"], "incomplete fixed screen")
        return max(_quantity(row["end_ms"]) for row in requests)
    require(len(requests) == len(mix), "incomplete arrival screen")
    end = Fraction()
    # One common clock for all classes, including the wait before the first arrival.
    # Dispatch latency is already in end_ms, which starts at scheduled arrival.
    for rows, trace in zip(requests, mix):
        require(
            len(rows) == len(trace["arrivals_ms"]) == trace["concurrency"],
            "incomplete arrival class",
        )
        for row, at in zip(rows, trace["arrivals_ms"]):
            require(row["arrival_ms"] == at, "arrival drift")
            end = max(end, _quantity(at) + _quantity(row["end_ms"]))
    return end


def assess(case, request, receipt, quoted_seconds):
    """Use only the original verified receipt, including warmups and failed screens.

    The caller owns evidence verification. Check the accounting bindings here too
    so a differently scheduled or partial arm cannot silently reduce its charge.
    """
    price = case.get("price")
    require(isinstance(price, dict), "screen usage requires a price")
    if isinstance(quoted_seconds, dict):
        require(
            quoted_seconds.get("candidate", request["candidate"]) == request["candidate"]
            and quoted_seconds.get("settings", request["treatment"]) == request["treatment"],
            "different quoted screen candidate",
        )
        quote = quote_ns(quoted_seconds)
    else:
        quote = ceil_ns(quoted_seconds)
    require(
        quote > 0
        and request["case_sha256"] == digest(case)
        and receipt["request_sha256"] == digest(request)
        and receipt["protocol"] == contract.protocol_for(case)
        and receipt["candidate"] == request["candidate"] == digest(request["treatment"])
        and digest(case["baseline"]) == digest(request["control"]),
        "different or unpriced scheduled screen",
    )
    cells = receipt["cells"]
    require(
        len(cells) == (1 if case.get("traffic") is not None else len(case["workloads"])) and cells,
        "missing screen cells",
    )
    rounds = len(cells[0]["pairs"])
    require(4 <= rounds <= 11, "missing or excessive screen rounds")
    names = ("control", "treatment")
    cards = {}
    for name in names:
        shape = [request[name][k] for k in ("tp", "dp", "pp")]
        require(all(type(v) is int and 0 < v < 2**31 for v in shape), "invalid topology")
        cards[name] = math.prod(shape)
    windows = {name: [] for name in names}
    drains = {name: [] for name in names}
    for index, cell in enumerate(cells):
        require(len(cell["pairs"]) == rounds, "incomplete screen rounds")
        for j, pair in enumerate(cell["pairs"]):
            require(len(pair) == 2, "incomplete paired screen")
            for name, arm in zip(names[::-1] if j % 2 else names, pair):
                require(
                    arm["arm"] == ("control" if name == "control" else request["candidate"])
                    and arm["released"] is True
                    and digest(arm["activation"])
                    == digest(contract.activation_settings(case, request[name]))
                    and len(arm["rank_proofs"]) == cards[name],
                    "screen arm or card drift",
                )
                elapsed = _window(case, index, arm["requests"])
                require(elapsed > 0, "missing completion clock")
                drain = mix.tail_ns(arm) if mix.mixed(case) else 0
                drains[name].append(drain * cards[name])
                windows[name].append((elapsed * 10**6 + drain) * cards[name])
    # Round only the accumulated card times, not every request or every rank.
    observed = math.ceil(sum(sum(rows) for rows in windows.values()))
    setup = _quantity(price["setup_s"]) * rounds * len(cells) * sum(cards.values())
    reprofile = _quantity(price.get("reprofile_s", 0)) * cards["treatment"]
    overhead = math.ceil((setup + reprofile) * 10**9)
    return dict(
        schema="switch-screen-usage/v1",
        quoted_ns=quote,
        observed_floor_ns=observed,
        declared_overhead_ns=overhead,
        charged_ns=max(quote, observed + overhead),
        by_arm={
            name: dict(
                cards=cards[name],
                activations=len(rows),
                observed_floor_ns=math.ceil(sum(rows)),
                warmup_floor_ns=math.ceil(sum(rows[::rounds])),
                **({"drain_card_ns": sum(drains[name])} if mix.mixed(case) else {}),
            )
            for name, rows in windows.items()
        },
    )
