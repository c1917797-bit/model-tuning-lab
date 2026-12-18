"""Audit one CannBot CRC confirmation, read-only. No winner or model verdict."""

import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path


BASELINE_FACTORS = {"3ed2864": Decimal(1), "ba2de6e": Decimal("0.7")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate field {key}")
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, parse_float=Decimal, object_pairs_hook=unique)


def number(value, field, positive=False):
    require(type(value) in (int, Decimal), f"invalid {field}")
    value = Decimal(value)
    require(value.is_finite() and (not positive or value > 0), f"invalid {field}")
    return value


def cases(data, operator):
    require(data["operator"] == operator, "operator mismatch")
    rows = data["cases"]
    require(isinstance(rows, list) and rows, "empty or invalid cases")
    result = {}
    for row in rows:
        key = row["case_id"]
        require(isinstance(key, str) and key.strip() and key not in result,
                "invalid or duplicate case ID")
        result[key] = row
    return result


def measure(path, operator, targets):
    rows = cases(decode(path.read_bytes()), operator)
    require(rows.keys() == targets.keys(), f"{path.name}: incomplete or extra cases")
    times = {}
    for key, row in rows.items():
        require(row["passed"] is True, f"{path.name}: evaluator failed {key}")
        times[key] = number(row["elapsed_us"], "elapsed_us", positive=True)
    return times


def score_inputs(spec, scoring_revision):
    """Derive the scoring anchors without replacing the frozen raw measurements."""
    operator = spec["operator"]
    require(isinstance(operator, str) and operator.strip(), "invalid operator")
    rows = cases(spec, operator)
    factor = BASELINE_FACTORS[scoring_revision]
    baselines = {k: factor * number(r["baseline_us"], "baseline_us", positive=True)
                 for k, r in rows.items()}
    targets = {k: number(row["target_us"], "target_us", positive=True)
               for k, row in rows.items()}
    return operator, baselines, targets


def score_denominator(elapsed, anchor, target):
    return elapsed + anchor - 2 * target


def replay_score(times, baselines, targets):
    """Replay the standalone formula with the selected scoring anchors in microseconds."""
    ratios = []
    for key, elapsed in times.items():
        anchor, target = baselines[key], targets[key]
        require(anchor > target, f"invalid positive anchors for {key}")
        denominator = score_denominator(elapsed, anchor, target)
        require(denominator > 0, f"bad score denominator for {key}")
        ratios.append((anchor - target) / denominator)
    return 50 + 50 * sum(ratios) / len(ratios)


def audit(campaign, root, cycle, scoring_revision="3ed2864"):
    raw = campaign.read_bytes()
    spec = decode(raw)
    state = decode((root / "optimization/state.json").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == state["inputs"]["campaign_sha256"],
            "campaign digest differs from pinned input")
    operator, baselines, targets = score_inputs(spec, scoring_revision)
    require(1 <= cycle <= len(state["cycles"]), "cycle out of range (one-based)")
    record = state["cycles"][cycle - 1]
    check, result = record["confirmation"], record["acceptance"]
    count = check["required_reports"]
    require(type(count) is int and count >= 2, "need repeated measurements")
    require(record["parent"] != record["candidate"], "identical snapshots")
    scores, times = {}, {}
    for side in ("parent", "candidate"):
        snapshot = record[side]
        require(re.fullmatch(r"[a-f0-9]{32}", snapshot), "unexpected snapshot ID")
        start = check[side + "_start"]
        require(type(start) is int and start >= 1, "bad first report number")
        values = result["scores"][side]
        require(isinstance(values, list) and len(values) == count, "missing or extra scores")
        scores[side] = [number(v, "score") for v in values]
        times[side] = [measure(root / "reports" / f"{snapshot}-{n}.json", operator, targets)
                       for n in range(start, start + count)]
        for report, score in zip(times[side], scores[side]):
            # Only tolerate float serialization noise when matching stored facts.
            require(abs(replay_score(report, baselines, targets) - score) <= Decimal("1e-10"),
                    f"{side} score differs from measured timings")
    config = state["inputs"]["config"]
    repeats = config["improvement_repeats"]
    require(type(repeats) is int and count == 1 + repeats, "repeat count mismatch")
    threshold = number(result["minimum_gain"], "minimum_gain")
    require(threshold == number(config["min_score_improvement"], "configured minimum"),
            "threshold mismatch")
    gain = min(scores["candidate"]) - max(scores["parent"])
    recorded = number(result["conservative_gain"], "conservative_gain")
    require(abs(gain - recorded) <= Decimal("1e-12"), "gain mismatch")
    passed = gain > threshold
    require(record["improved"] is passed, "improved flag mismatch")
    expected = "accepted" if passed else "unconfirmed_improvement"
    require(result["status"] == expected, "score status disagrees with decimal comparison")
    return {
        "scope": "CRC measurement and confirmation only",
        "scoring_revision": scoring_revision,
        "cycle": cycle,
        "operator": operator,
        "scores": scores,
        "margin_points": gain,
        "minimum_exclusive": threshold,
        "score_rule_passed": passed,
        "candidate_at_target_every_repeat": [
            k for k, target in targets.items()
            if all(row[k] <= target for row in times["candidate"])
        ],
        "cases_us": {
            k: {"anchor": baselines[k], "target": targets[k],
                **{s: [r[k] for r in times[s]] for s in times}}
            for k in targets
        },
        "unchecked": ["strict oracle", "executed attributes", "binary identity",
                      "publication", "model impact"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cycle", type=int, required=True, help="one-based cycle number")
    parser.add_argument("--scoring-revision", choices=BASELINE_FACTORS, default="3ed2864",
                        help="CannBot baseline factor: 3ed2864 (default) uses 1, ba2de6e uses 0.7")
    args = parser.parse_args()
    try:
        summary = audit(args.campaign, args.root, args.cycle, args.scoring_revision)
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError, IndexError) as exc:
        parser.error(f"cannot audit evidence: {exc}")
    print(json.dumps(summary, default=str, indent=2))
    return 0 if summary["score_rule_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
