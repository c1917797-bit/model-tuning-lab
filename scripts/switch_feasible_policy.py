"""Rank only schedules cleared by both prompt families in a verified onset panel."""

from switch_onset_policy import GUARDS
from switch_trial import digest, require


_PLAN = ("batch", "limit", "native", "patched", "tail", "previous", "prior_reason", "prior_action")
_FAMILIES = ("distinct", "shared")


def _scope(pair):
    require(type(pair) is list and len(pair) == 2, "expected two onset families")
    for row in pair:
        require(
            type(row) is dict
            and all(k in row for k in _PLAN)
            and row.get("family") in _FAMILIES
            and type(row["batch"]) is int
            and row["batch"] in (1, 5, 8, 16)
            and row.get("input") == f"{row['family']}-{row['batch']}"
            and type(row["limit"]) is int
            and 1 <= row["limit"] <= 16
            and all(
                type(row[k]) is str and row[k] for k in ("previous", "prior_action", "prior_reason")
            ),
            "invalid onset plan",
        )
        for arm in ("native", "patched", "tail"):
            cuts = row[arm]
            require(
                type(cuts) is list
                and all(type(n) is int and 0 < n <= row["limit"] for n in cuts)
                and sum(cuts) == 24
                and cuts[-8:] == [1] * 8,
                "invalid onset schedule",
            )
        prefix = row["patched"][:-8]
        split = prefix if prefix[-1] == 1 else [*prefix[:-1], prefix[-1] - 1, 1]
        require(
            row["native"] == [row["limit"]] + [1] * (24 - row["limit"])
            and len(split) > 1
            and split[1] > 1
            and row["tail"] == split + [1] * 8,
            "unmatched native or split-tail schedule",
        )
    a, b = pair
    require(
        a["family"] != b["family"] and all(a[k] == b[k] for k in _PLAN),
        "different onset plans or duplicate family",
    )
    return {k: a[k] for k in _PLAN}


def _passes(data):
    fields = ("passed", "stable", "total_supported")
    require(
        type(data) is dict
        and all(type(data.get(k)) is bool for k in fields)
        and type(data.get("veto")) is list
        and all(key in GUARDS for key in data["veto"]),
        "invalid direct comparison",
    )
    return all(data[k] for k in fields) and not data["veto"]


def _rank(pair, plan):
    same = plan["patched"] == plan["tail"]
    reasons = []
    supported = dict(original=True, tail=not same, tail_vs_original=not same)
    for row in sorted(pair, key=lambda r: r["family"]):
        data = row.get("direct")
        require(
            type(data) is dict and {"original", "tail", "tail_vs_original"} <= data.keys(),
            "missing direct comparisons",
        )
        for key in supported:
            if same and key != "original":
                require(data[key] is None, "duplicate evidence for same cuts")
            elif not _passes(data[key]):
                supported[key] = False
                reasons.append(f"{key}:{row['family']}")
    eligible = []
    if supported["original"]:
        eligible.append("patched")
    if supported["tail"]:
        eligible.append("tail")
    selected = eligible[0] if eligible else "native"
    if len(eligible) == 2 and supported["tail_vs_original"]:
        selected = "tail"
    return dict(
        batch=plan["batch"],
        limit=plan["limit"],
        selected=selected,
        cuts=plan[selected].copy(),
        eligible=eligible,
        reasons=reasons,
        default_enabled=False,
        deployment_permitted=False,
        service_evidence=False,
    )


def decide(pair):
    """Direct comparison only breaks a tie between two eligible schedules."""
    return _rank(pair, _scope(pair))


def confirm(oldpair, newpair):
    """The caller independently verifies the two worker sets and their evidence pins."""
    plan = _scope(oldpair)
    require(plan == _scope(newpair), "changed onset plan between rounds")
    old, new = _rank(oldpair, plan), _rank(newpair, plan)

    def observations(pair):
        return digest({r["family"]: r["direct"] for r in pair})

    selected = "native"
    if old["selected"] != new["selected"]:
        reason = "selection_changed"
    elif old["selected"] == "native":
        reason = "both_native"
    elif observations(oldpair) == observations(newpair):
        reason = "duplicate_observation"
    else:
        selected = old["selected"]
        reason = "confirmed_twice"
    return dict(
        batch=old["batch"],
        limit=old["limit"],
        selected=selected,
        cuts=plan[selected].copy(),
        review=selected != "native",
        reason=reason,
        default_enabled=False,
        deployment_permitted=False,
        service_evidence=False,
    )
