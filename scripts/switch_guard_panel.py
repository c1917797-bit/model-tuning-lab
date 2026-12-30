"""Audit repeated fixed-step signals against matched same-code controls."""

from collections import defaultdict
from statistics import median

import switch_guard_anchor as anchor
import switch_guard_signs as signs
from switch_prefill_metrics import _LAST, _metric
from switch_step_noise import STEPS
from switch_trial import require


def unpack(workers):
    """Recover all positions from digest-bound direct receipts, excluding warmup."""
    cells = defaultdict(dict)
    for worker, mode in enumerate(("direct0", "direct1")):
        for record in workers[mode]["rows"]:
            block = record["block"]
            if block < 0:
                continue
            key = record["input"], record["limit"]
            unit = cells[key].setdefault(
                (worker, block), dict(block=block, worker=worker, order=[], times={})
            )
            s = record["stamps"]
            unit["order"].append(record["arm"])
            unit["times"][record["arm"]] = {k: y - x for k, x, y in zip(STEPS, s[1:], s[2:])}
    return {k: list(rows.values()) for k, rows in cells.items()}


def _round(rows, reference, arms):
    result = signs.audit(rows, reference, arms)
    for k, data in result.items():
        drop = _metric(rows, reference, arms, k)["median_drop"]
        data.update(
            drop=float(drop),
            crossed=drop <= -_LAST,
            raw_signal=drop <= -_LAST and 20 * data["block_tail"] <= signs.BLOCK_MASKS,
            simultaneous=drop <= -_LAST and 20 * data["block_max_tail"] <= signs.BLOCK_MASKS,
        )
    return result


def compare(first, second, ref, arms, previous=None):
    info = anchor.audit(first, second, ref, arms)
    early = _round(first, ref, arms)
    later = _round(second, ref, arms)
    if previous is not None:
        for measurements, label in [(early, "prior"), (later, "repeat")]:
            for k, row in measurements.items():
                m = previous[label]["metrics"][k]
                require(
                    row["drop"] == m["median_drop"] and row["crossed"] == m["veto"],
                    "different clock or threshold",
                )
        peak = previous["repeat"]["peak"]
        require(
            info["mean_delta_ns"] == peak["mean_delta_ns"]
            and info["posthoc_ns"] == peak["mean_at_native_peak_ns"]
            and info["relocation_rate"] == peak["relocation_rate"],
            "different peak accounting",
        )
    repeated = [k for k in STEPS if early[k]["simultaneous"] and later[k]["simultaneous"]]
    leads = [k for k in repeated if previous is not None and k in previous["supported"]]
    return dict(prior=early, repeat=later, peak=info, repeated=repeated, leads=leads)


def _summary(rows):
    require(rows, "empty diagnostic selection")
    result = {}
    for phase in ("prior", "repeat"):
        result[phase] = {
            name: dict(
                steps=sum(d[name] for r in rows for d in r[phase].values()),
                cells=sum(any(d[name] for d in r[phase].values()) for r in rows),
            )
            for name in ("crossed", "raw_signal", "simultaneous")
        }
    return dict(
        result,
        comparisons=len(rows),
        repeated=sum(len(r["repeated"]) for r in rows),
        leads=sum(len(r["leads"]) for r in rows),
        mean_relocation_rate=sum(r["peak"]["relocation_rate"] for r in rows) / len(rows),
        median_frozen_ns=median(r["peak"]["mean_fixed_ns"] for r in rows),
        median_posthoc_ns=median(r["peak"]["posthoc_ns"] for r in rows),
        sign_changes=sum(r["peak"]["mean_fixed_ns"] * r["peak"]["posthoc_ns"] < 0 for r in rows),
    )


def inspect(feedback, first, second):
    groups = defaultdict(list)
    actions = []
    seen = set()
    for c in feedback["choices"]:
        b, n = c["batch"], c["limit"]
        same = "tail" not in c["options"]
        for family in ("distinct", "shared"):
            index = f"{family}-{b}", n
            require(
                index in first and index in second and index not in seen,
                "different paired step panel",
            )
            seen.add(index)
            before, after = first[index], second[index]

            def record(label, ref, arms, previous=None):
                outcome = compare(before, after, ref, arms, previous)
                groups[label].append(dict(outcome, batch=b, limit=n, family=family))
                return outcome

            native = record("native_repeat", "native", ("repeat",))
            nuisance = set(native["repeated"])
            if same:
                matched = record("matched_repeat", "patched", ("placebo",))
                nuisance.update(matched["repeated"])
            for name, o in c["options"].items():
                arms = (
                    ("patched", "placebo")
                    if same
                    else (("patched",) if name == "patched" else ("placebo",))
                )
                row = o["families"][family]
                result = record("candidate", "native", arms, row)
                groups["candidate"][-1]["name"] = name
                for step in row["supported"]:
                    if step not in STEPS:
                        continue
                    control = step in nuisance
                    keep = step in result["leads"] and not control
                    actions.append(
                        dict(
                            batch=b,
                            limit=n,
                            name=name,
                            family=family,
                            step=step,
                            overlapping_control=control,
                            action="independent_square_retest" if keep else "inspect_noise",
                        )
                    )
    require(seen == second.keys(), "unmatched retest cells")
    return dict(
        details=dict(groups),
        summary={k: _summary(v) for k, v in groups.items()},
        actions=actions,
        block_masks=signs.BLOCK_MASKS,
        square_masks=signs.SQUARE_MASKS,
        promotion_permitted=False,
    )
