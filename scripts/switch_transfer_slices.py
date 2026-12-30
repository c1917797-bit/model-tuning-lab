"""Descriptive holdout slices. No selection, forecasting, or training from outcomes."""

from statistics import mean

from switch_trial import digest, require
from switch_tuning import _finite


_AXES = (
    "model",
    "checkpoint_sha256",
    "structure_sha256",
    "hardware_sha256",
    "parallelism",
    "traffic_sha256",
    "workloads_sha256",
    "dominant",
    "protocol",
    "pp_layout_sha256",
)
_UNKNOWN = "unknown"


def describe(record):
    """Keep only the public target descriptors. Hash the entire optional PP plan."""
    env, protocol = record.get("environment", {}), record.get("protocol", {})

    def layout(arm):
        cfg = protocol.get(arm, {})
        axes = ("tp", "dp", "pp")
        return "-".join(f"{key}{cfg[key]}" for key in axes) if all(k in cfg for k in axes) else None

    pipeline = protocol.get("pipeline")
    # Display names can alias one state. Keep legacy index-only groups
    # separate, even when the index hash happens to equal a payload pin.
    kind = "weights_sha256" if "weights_sha256" in protocol else "weight_index_sha256"
    left, right = layout("control"), layout("treatment")
    return dict(
        model=env.get("model", _UNKNOWN),
        checkpoint_sha256=digest([kind, protocol[kind]]) if kind in protocol else _UNKNOWN,
        structure_sha256=digest(env["structure"]) if "structure" in env else _UNKNOWN,
        hardware_sha256=digest(protocol["hardware"]) if "hardware" in protocol else _UNKNOWN,
        parallelism=f"{left}->{right}" if left and right else _UNKNOWN,
        traffic_sha256=digest(protocol.get("traffic")),
        workloads_sha256=digest(protocol["workloads"]) if "workloads" in protocol else _UNKNOWN,
        dominant=protocol.get("dominant", _UNKNOWN),
        protocol=protocol.get("name", _UNKNOWN),
        pp_layout_sha256=digest(pipeline) if pipeline is not None else _UNKNOWN,
    )


def _slice(rows, charged, threshold):
    from switch_joint_holdout import STRATEGIES, _added, _attempt_costs, _common, _strategy

    strategies = {key: _strategy(rows, key) for key in STRATEGIES}
    added = [r for r in rows if _added(r)]
    result = dict(
        targets=len(rows),
        common=_common(rows),
        strategies=strategies,
        added=_strategy(added, "calibrated", opportunities=len(rows)),
    )
    if charged is not None:
        result["spent_card_ns"] = sum(charged[t["id"]] for t in rows)

        def summarize_costs(selected, key):
            # Only card-ns from this verified prefix belong in the slices. Do
            # not duplicate the target IDs, cost evidence or onboarding journals.
            attempts = [
                dict(t, cost={"onboarding_hours": None}) for t in selected if t["attempts"][key]
            ]
            costs = _attempt_costs(attempts, key, charged, threshold)
            costs.pop("paired_targets")
            costs.pop("attempt_onboarding_hours")
            return costs

        for key in STRATEGIES:
            strategies[key].update(summarize_costs(rows, key))
        result["added"].update(summarize_costs(added, "calibrated"))
    return result


def _equal_group(groups, label):
    from switch_joint_holdout import STRATEGIES

    known = [row for name, row in groups.items() if name != _UNKNOWN]
    common = [row["common"]["mae"] for row in known if row["common"]["count"]]
    rates = {
        key: [
            row["strategies"][key]["negative_transfer_rate"]
            for row in known
            if row["strategies"][key]["attempts"]
        ]
        for key in STRATEGIES
    }
    # statistics.mean accumulates float ratios exactly, avoiding overflow when
    # multiple large but finite MAEs have a representable mean.
    return dict(
        **{label: len(known)},
        unknown_targets=groups.get(_UNKNOWN, {}).get("targets", 0),
        **{"common_" + label: len(common)},
        common_mae={k: mean(row[k] for row in common) if common else None for k in STRATEGIES},
        **{"attempted_" + label: {k: len(v) for k, v in rates.items()}},
        negative_transfer_rate={k: mean(v) if v else None for k, v in rates.items()},
    )


def summarize(trials, *, charged=None, threshold=0.0):
    """Each dimension partitions the same trials. Never add costs across dimensions."""
    require(_finite(threshold) and threshold >= 0, "invalid transfer threshold")
    ids = {row["id"] for row in trials}
    require(len(ids) == len(trials), "duplicate slice target")
    if charged is not None:
        require(
            type(charged) is dict
            and charged.keys() == ids
            and all(type(ns) is int and ns > 0 for ns in charged.values()),
            "need exact verified charges for the selected prefix",
        )
    buckets = {axis: {} for axis in _AXES}
    for row in trials:
        context = row.get("context", {})
        require(
            all(_finite(x) and x >= 0 for x in row["errors"].values()),
            "invalid forecast error",
        )
        for axis, groups in buckets.items():
            default = row.get("model", _UNKNOWN) if axis == "model" else _UNKNOWN
            label = context.get(axis, default)
            require(type(label) is str and label.strip(), "missing slice label")
            groups.setdefault(label, []).append(row)
    by = {
        axis: {label: _slice(groups[label], charged, threshold) for label in sorted(groups)}
        for axis, groups in buckets.items()
    }
    return dict(
        targets=len(trials),
        by=by,
        equal_model=_equal_group(by["model"], "models"),
        equal_checkpoint=_equal_group(by["checkpoint_sha256"], "checkpoints"),
    )
