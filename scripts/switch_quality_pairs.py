"""Pure three-round paired quality arithmetic over previously verified scores."""

from fractions import Fraction
from math import isqrt
import re


_ROUNDS = 3
_BP = 10_000
_METRICS = {"accuracy": "correct", "truncation": "truncated"}


def _fields(row, keys, context):
    if type(row) is not dict or row.keys() != keys:
        raise ValueError(f"{context}: unexpected or missing fields")


def validate(samples, gates):
    """Check the ordered sample manifest and exhaustive gates before collection."""
    if type(samples) is not list or not samples:
        raise ValueError("expected a nonempty sample list")
    seen, names = set(), set()
    for pos, sample in enumerate(samples):
        _fields(sample, {"id", "category"}, f"sample {pos}")
        key, name = sample["id"], sample["category"]
        if (
            type(key) is not str
            or not re.fullmatch("[0-9a-f]{64}", key)
            or key == "0" * 64
            or key in seen
        ):
            raise ValueError(f"sample {pos}: invalid or duplicate SHA-256")
        if type(name) is not str or not name.strip() or name.strip() != name:
            raise ValueError(f"sample {pos}: invalid category")
        seen.add(key)
        names.add(name)
    _fields(gates, {"overall", "categories"}, "gates")
    _fields(gates["categories"], names, "category gates")
    for gate in (gates["overall"], *gates["categories"].values()):
        _fields(gate, {"accuracy_bp", "truncation_bp"}, "gate")
        if any(type(bp) is not int or not 0 <= bp <= _BP for bp in gate.values()):
            raise ValueError("gate must be an integer in [0, 10000] basis points")


def _check_arm(samples, arm, name):
    if type(arm) is not list or len(arm) != _ROUNDS:
        raise ValueError(f"{name}: expected three rounds")
    for number, rows in enumerate(arm, 1):
        if type(rows) is not list or len(rows) != len(samples):
            raise ValueError(f"{name} round {number}: expected every sample exactly once")
        for pos, (sample, row) in enumerate(zip(samples, rows)):
            context = f"{name} round {number} sample {pos}"
            _fields(row, {"id", "correct", "truncated"}, context)
            if type(row["id"]) is not str or row["id"] != sample["id"]:
                raise ValueError(f"{context}: sample identity/order mismatch")
            if any(type(row[key]) is not bool for key in _METRICS.values()):
                raise ValueError(f"{context}: expected boolean scores")


def _bp(count, total):
    value = Fraction(count * _BP, total)
    return {"numerator": value.numerator, "denominator": value.denominator}


def _stats(counts, n):
    # Sample variance of the three run rates, expressed in squared basis points.
    num = (_ROUNDS * sum(x * x for x in counts) - sum(counts) ** 2) * _BP**2
    den = _ROUNDS * (_ROUNDS - 1) * n**2
    lower = isqrt(num // den)
    return {
        "count": sum(counts),
        "mean_bp": _bp(sum(counts), _ROUNDS * n),
        "range_bp": _bp(max(counts) - min(counts), n),
        "sample_sd_bp": {"lower": lower, "upper": lower + (lower**2 * den < num)},
    }


def _paired(indices, left, right, field):
    b = c = increases = decreases = 0
    for index in indices:
        x, y = left[index][field], right[index][field]
        b += x
        c += y
        increases += y > x
        decreases += y < x
    if field == "truncated":
        increases, decreases = decreases, increases
    n = len(indices)
    return {
        "baseline": b,
        "candidate": c,
        "baseline_bp": _bp(b, n),
        "candidate_bp": _bp(c, n),
        "delta_bp": _bp(c - b, n),
        "wins": increases,
        "losses": decreases,
        "unchanged": n - increases - decreases,
    }


def _aggregate(rows, n, metric, tolerance):
    b = [row["baseline"] for row in rows]
    c = [row["candidate"] for row in rows]
    delta = sum(c) - sum(b)
    adverse = -delta if metric == "accuracy" else delta
    verdict = "within_limits"
    if adverse * _BP > tolerance * n * _ROUNDS:
        # Compare the mean adverse shift to the full baseline run-to-run range.
        verdict = "regression" if adverse > _ROUNDS * (max(b) - min(b)) else "inconclusive"
    return {
        "baseline": _stats(b, n),
        "candidate": _stats(c, n),
        "delta_bp": _bp(delta, n * _ROUNDS),
        "tolerance_bp": tolerance,
        "verdict": verdict,
        **{key: sum(row[key] for row in rows) for key in ("wins", "losses", "unchanged")},
    }


def _report(indices, baseline, candidate, gate):
    rounds = [
        {
            "round": number,
            **{metric: _paired(indices, left, right, field) for metric, field in _METRICS.items()},
        }
        for number, (left, right) in enumerate(zip(baseline, candidate), 1)
    ]
    return {
        "sample_count": len(indices),
        "rounds": rounds,
        **{
            metric: _aggregate(
                [row[metric] for row in rounds], len(indices), metric, gate[metric + "_bp"]
            )
            for metric in _METRICS
        },
    }


def compare(samples, baseline, candidate, gates):
    """Summarize paired scores. Caller verifies source, activation and run identities."""
    validate(samples, gates)
    _check_arm(samples, baseline, "baseline")
    _check_arm(samples, candidate, "candidate")
    indices = {}
    for pos, sample in enumerate(samples):
        indices.setdefault(sample["category"], []).append(pos)
    overall = _report(range(len(samples)), baseline, candidate, gates["overall"])
    categories = {
        name: _report(indices[name], baseline, candidate, gates["categories"][name])
        for name in sorted(indices)
    }
    reasons = []
    verdict = "within_limits"
    groups = [("overall", overall)] + [
        (f"categories.{name}", report) for name, report in categories.items()
    ]
    for scope, report in groups:
        for metric in _METRICS:
            status = report[metric]["verdict"]
            if status != "within_limits":
                reasons.append(f"{scope}.{metric}.{status}")
                if verdict != "regression":
                    verdict = status
    return {
        "schema": "switch-quality-pairs/v1",
        "repetitions": _ROUNDS,
        "verdict": verdict,
        "reasons": reasons,
        "overall": overall,
        "categories": categories,
        "quality_evidence": False,
        "deployment_permitted": False,
    }
