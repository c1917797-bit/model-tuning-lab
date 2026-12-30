"""Integer card-nanosecond planning for the two paired query_rewrite stages."""

import switch_query_rewrite as workload
import switch_rewrite_metrics as metrics
import switch_rewrite_preflight as prep
from switch_trial import digest, require

PRICE = "switch-rewrite-price/v1"
_STAGES = (("front", metrics.CONTROL), ("comparison", metrics.INCUMBENT))
_SECTIONS = ("batches", "coverage")
_COUNTS = (
    "activations",
    "groups",
    "scheduled_requests",
    "padding",
    "input_tokens",
    "output_tokens",
    "draft_tokens",
)


def _integer(x, minimum=0):
    return type(x) is int and minimum <= x < 2**63


def _rate(row, width, draft):
    require(
        type(row) is dict
        and row.keys()
        == {
            "batch",
            "prefill_tps",
            "decode_tps",
            "draft_tps",
            "startup_ns",
            "release_ns",
            "group_ns",
        }
        and _integer(row["batch"], 1)
        and row["batch"] == width
        and _integer(row["prefill_tps"], 1)
        and _integer(row["decode_tps"], 1)
        and _integer(row["draft_tps"], int(draft > 0))
        and all(_integer(row[k]) for k in ("startup_ns", "release_ns", "group_ns")),
        "invalid rewrite batch rate or nanosecond overhead",
    )


def _bindings(plan, price, identity):
    """Recheck frozen lengths and settings, leaving corpus and engine audit to the caller."""
    metrics.check_plan(plan, "coverage")
    p = plan.get("preflight")
    require(
        type(p) is dict
        and p.get("schema") == prep.SCHEMA
        and p.get("feasibility_checked") is True
        and p.get("feasible") is True
        and type(p.get("tokens")) is dict
        and p["tokens"].keys() == prep.SIDES.keys()
        and len(plan["prompts"]) == workload.ROWS
        and len(plan["batches"][0]["groups"]) == workload.COMMON,
        "feasible rewrite preflight with both tokenizers required",
    )
    require(
        type(price) is dict
        and price.keys() == {"schema", "plan_sha256", "arms"}
        and price["schema"] == PRICE
        and price["plan_sha256"] == identity
        and type(price["arms"]) is dict
        and price["arms"].keys() == prep.ROLES.keys(),
        "unbound rewrite price",
    )
    base = digest({k: v for k, v in plan.items() if k != "preflight"})
    require(p.get("base_plan_sha256") == base, "preflight base drift")
    encodings = {}
    for role, tok in p["tokens"].items():
        prep._tokens(plan, role, tok, p["profiles"][role]["model"])
        encodings[role] = digest(tok)
    out = {}
    for name, role in prep.ROLES.items():
        spec = plan["arms"][name]
        case, cfg = prep._layout(p["profiles"], name)
        settings = prep.settings(cfg, case.get("chunked_prefill", True))
        report = p["capacity"][name]
        if "traffic" in case:
            require(
                role == "new"
                and report.get("screen_case_sha256") == digest(case)
                and report.get("screen_traffic_sha256") == prep.capacity.screen_trace(case),
                "mismatched target screening trace",
            )
            case = prep.capacity.fixed_profile(case)
        else:
            require(
                not {"screen_traffic_sha256", "screen_case_sha256"}.intersection(report),
                "unexpected screening trace",
            )
        require(
            report["feasible"] is True
            and report["reasons"] == []
            and report["plan_sha256"] == base
            and report["tokens_sha256"] == encodings[role]
            and report["cfg_sha256"] == digest(cfg)
            and report["case_sha256"] == digest(case)
            and report["requests"] == workload.ROWS
            and report["max_tokens"] == plan["max_tokens"]
            and len(report["batches"]) == len(metrics.WIDTHS)
            and all(
                b["feasible"] is True and b["batch"] == n and b["reasons"] == []
                for b, n in zip(report["batches"], metrics.WIDTHS)
            )
            and _integer(cfg["mtp"])
            and cfg["prefix_cache"] == 0
            and spec["devices"] == cfg["tp"] * cfg["dp"] * cfg["pp"],
            "infeasible or mismatched rewrite arm",
        )
        a = price["arms"][name]
        require(
            type(a) is dict
            and a.keys() == {"arm_sha256", "settings_sha256", "batches"}
            and a["arm_sha256"] == digest(spec)
            and a["settings_sha256"] == p["settings_sha256"][name] == settings
            and type(a["batches"]) is list
            and len(a["batches"]) == len(metrics.WIDTHS),
            "unbound rewrite arm price or settings",
        )
        for width, row in zip(metrics.WIDTHS, a["batches"]):
            _rate(row, width, cfg["mtp"])
        out[name] = (spec["devices"], cfg["mtp"], p["tokens"][role]["requests"], a["batches"])
    return out


def _duration(tokens, tps):
    # Round each group and cost component up separately, including the final
    # partial nanosecond. A disabled draft path may have a zero declared rate.
    return (tokens * 1_000_000_000 + tps - 1) // tps if tokens else 0


def _activation(binding, cell, index, limit):
    devices, draft, requests, rates = binding
    rate = rates[index]
    inputs = [sum(requests[k]["input_tokens"] for k in keys) for keys in cell["groups"]]
    groups = len(inputs)
    output = cell["batch"] * limit
    # No assumed accepted prefix. Each possible post-prefill position may
    # require the entire proposal width plus its independent verification.
    proposed = cell["batch"] * (limit - 1) * draft
    decode = _duration(output, rate["decode_tps"])
    mtp = _duration(proposed, rate["draft_tps"])
    group_ns = [
        devices * (_duration(n, rate["prefill_tps"]) + decode + mtp + rate["group_ns"])
        for n in inputs
    ]
    start = devices * rate["startup_ns"]
    release = devices * rate["release_ns"]
    return dict(
        devices=devices,
        mtp=draft,
        activations=1,
        groups=groups,
        scheduled_requests=groups * cell["batch"],
        padding=cell.get("padding", 0),
        input_tokens=sum(inputs),
        output_tokens=groups * output,
        draft_tokens=groups * proposed,
        startup_ns=start,
        release_ns=release,
        group_input_tokens=inputs,
        group_card_ns=group_ns,
        total_ns=start + sum(group_ns) + release,
    )


def _pair(plan, bindings, control, section, index):
    names = (control, metrics.CANDIDATE)
    cell = plan[section][index]
    arms = {name: _activation(bindings[name], cell, index, plan["max_tokens"]) for name in names}
    one = sum(a["total_ns"] for a in arms.values())
    warmups, repeats = plan["warmups"], plan["repeats"]
    rounds = [
        dict(warmup=i < warmups, order=list(names if i % 2 == 0 else names[::-1]), total_ns=one)
        for i in range(warmups + repeats)
    ]
    return dict(
        per_activation=arms,
        rounds=rounds,
        warmup_ns=warmups * one,
        measured_ns=repeats * one,
        total_ns=len(rounds) * one,
    )


def estimate(plan, price):
    """Price a previously checked immutable plan. No spending cap or authorization."""
    require(type(plan) is dict, "checked plan required")
    identity = digest(plan)
    try:
        bindings = _bindings(plan, price, identity)
    except (KeyError, AttributeError, TypeError, IndexError):
        raise ValueError("incomplete rewrite preflight or price") from None
    batches = []
    counts = dict.fromkeys(_COUNTS, 0)
    for i, width in enumerate(metrics.WIDTHS):
        stages = {}
        total = 0
        for stage, control in _STAGES:
            stages[stage] = {}
            for section in _SECTIONS:
                row = stages[stage][section] = _pair(plan, bindings, control, section, i)
                total += row["total_ns"]
                for arm in row["per_activation"].values():
                    for k in counts:
                        counts[k] += len(row["rounds"]) * arm[k]
        batches.append(dict(batch=width, stages=stages, total_ns=total))

    def totals(field):
        return {
            stage: {
                section: sum(b["stages"][stage][section][field] for b in batches)
                for section in _SECTIONS
            }
            for stage, _ in _STAGES
        }

    return dict(
        schema="switch-rewrite-cost/v1",
        scope="offline_estimate",
        unit="card_ns",
        plan_sha256=identity,
        price_sha256=digest(price),
        counts=counts,
        stage_ns=totals("total_ns"),
        warmup_ns=totals("warmup_ns"),
        measured_ns=totals("measured_ns"),
        total_ns=sum(b["total_ns"] for b in batches),
        batches=batches,
        timing_measured=False,
        device_requested=False,
        service_evidence=False,
        deployment_permitted=False,
    )
