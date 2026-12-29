"""Forward-only paired replay of fixed-batch review decisions and later originals."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import switch_joint_rank as rank
import switch_query_rewrite as workload
import switch_rewrite_cutoff as cutoff
import switch_rewrite_history as history
import switch_rewrite_outcome as outcome
import switch_rewrite_separation as separation
import switch_space
from switch_trial import digest, require, script_id

_OPTIONS = {
    "screen_allocation",
    "screen_allocation_sha256",
    "screen_diagnostic",
    "screen_model",
    "aux_trace",
    "calibration_audit",
}
_QUALITY = "independent_quality_rejection"


def _claim(envelope, seen):
    history._checked(envelope, seen)
    for pin in envelope.get("quality", {}).get("proofs", []):
        require(pin not in seen, "overlapping quality executions")
        seen.add(pin)


def _paths(options, names):
    return {k: Path(v) if k in names and v is not None else v for k, v in options.items()}


def _replay(day, root):
    history._fields(day, "before case policy profile reserves receipts options audit_sha256")
    case, book = day["case"], day["reserves"]
    opts = day["options"]
    require(type(opts) is dict and opts.keys() <= _OPTIONS, "unexpected replay options")
    shadow, blocked = {}, set()
    result = rank.plan(
        case,
        switch_space.enumerate_space(case),
        day["profile"],
        day["policy"],
        day["receipts"],
        root=root,
        before=day["before"],
        rewrite_reserves=book,
        _review_audit=shadow,
        _blocked=blocked,
        **_paths(opts, {"screen_diagnostic", "screen_model"}),
    )
    require(digest(shadow) == day["audit_sha256"], "changed dated review audit")
    scopes = {entry["plan"]["scope"] for entry in book["entries"]}
    require(len(scopes) == 1, "mixed scope in review audit")
    forbidden = set(day["profile"].get("execution_fingerprints", []))
    forbidden.update(map(separation.fingerprint, blocked.union(result.get("verified_ids", []))))
    for prior in book.get("reviews", []):
        _claim(prior, forbidden)
    return dict(
        before=day["before"],
        scope=next(iter(scopes)),
        audit_sha256=digest(shadow),
        draws=shadow["draws"],
        diverged=shadow["diverged"],
        change=shadow["draws"][-1]["change"],
    ), forbidden


def _quality_key(proof):
    contract = proof["contract"]
    return digest({k: v for k, v in contract.items() if k != "observation_sha256"})


def _score(book, candidate, label, forbidden, used):
    key = book["quotes"][candidate]["plan_sha256"]
    entry = next(r for r in book["entries"] if digest(r["plan"]) == key)
    expected = label["expected"]
    identities = set()
    _claim(expected, identities)
    require(identities.isdisjoint(used | forbidden), "reused review, screen, or outcome evidence")
    used.update(identities)
    reasons = book.get("recall", {}).get("held", {}).get(candidate, [])
    accounting = _paths(label["accounting"], {"diagnostic", "diagnostic_model"})
    actual = dict(plan=entry["plan"], price=accounting["price"])
    scored = outcome.evaluate(
        actual,
        label["receipts"],
        accounting,
        expected=expected,
        reasons=reasons,
    )
    # The envelope is tied to a new observation, but the quality protocol and
    # actual checked models, labels, stop conditions and gates must match.
    if _QUALITY in scored["matched_reasons"]:
        known = {
            _quality_key(row["quality"])
            for row in book["reviews"]
            if row["observation"]["plan_sha256"] == key
            and row["review"]["disposition"] == "defer"
            and "quality" in row
        }
        if _quality_key(expected["quality"]) not in known:
            # Preserve a separately corroborated performance decline. A new
            # veto under different conditions cannot establish a repeat.
            record = expected["observation"]
            checked = outcome._classify(record, history._regressions(record), reasons)
            if checked["status"] != "repeat_failure":
                checked.update(status="unscored", reasons=["different_quality_protocol"])
            scored.update(checked)
    return dict(scored, complete=len(label["receipts"]) == 4)


def _pair(base, other):
    if not (
        base
        and other
        and base["complete"]
        and other["complete"]
        and base["formal_ns"] is not None
        and other["formal_ns"] is not None
    ):
        return None
    return dict(
        formal_delta_ns=other["formal_ns"] - base["formal_ns"],
        failure_delta_ns=other["failure_ns"] - base["failure_ns"],
    )


def measure(days, labels=(), *, root=rank.ROOT):
    """Use exactly one frozen opportunity per day. Future labels never enter rank.plan."""
    require(days, "need a dated screening opportunity")
    dates = [cutoff._day(day["before"]) for day in days]
    require(dates == sorted(set(dates)), "need strictly increasing unique audit days")
    opportunities = [_replay(day, root) for day in days]
    scopes = {row["scope"] for row, _ in opportunities}
    require(len(scopes) == 1, "cannot aggregate fixture and engine histories")
    # Keep one original task at a time. Store only its checked classification.
    by_day = {
        day["before"]: (
            day["reserves"],
            {q["plan_sha256"]: k for k, q in day["reserves"]["quotes"].items()},
            forbidden,
        )
        for day, (_, forbidden) in zip(days, opportunities)
    }
    grouped, used = defaultdict(dict), set()
    for label in labels:
        history._fields(label, "receipts accounting expected")
        envelope = label["expected"]
        require(cutoff.validate(envelope["review"]) is not None, "undated later observation")
        day, key = envelope["review"]["observed_on"], envelope["observation"]["plan_sha256"]
        require(day in by_day, "unpaired day")
        book, keys, forbidden = by_day[day]
        require(key in keys, "outcome outside checked plans")
        candidate = keys[key]
        require(candidate not in grouped[day], "ambiguous outcome")
        grouped[day][candidate] = _score(book, candidate, label, forbidden, used)
    rows = []
    for row, _ in opportunities:
        last, observed = row["draws"][-1], grouped[row["before"]]
        base = observed.get(last["baseline"]["candidate"])
        other = observed.get(last["reviewed"]["candidate"])
        direct = row["change"] == "direct_hold"
        row.update(
            status=(base["status"] if base else "unscored") if direct else "no_direct_hold",
            baseline_outcome=base,
            reviewed_outcome=other,
            observed_pair=_pair(base, other) if row["diverged"] else None,
            missing_baseline_outcome=direct and not base,
        )
        rows.append(row)
    counts = Counter(row["status"] for row in rows)
    pairs = [row["observed_pair"] for row in rows if row["observed_pair"] is not None]
    return dict(
        schema="switch-rewrite-impact/v1",
        scope=next(iter(scopes)),
        scripts={
            n: script_id("switch_rewrite_" + n + ".py") for n in ("impact", "shadow", "outcome")
        },
        days=rows,
        counts={
            key: counts[key]
            for key in ("repeat_failure", "possible_false_hold", "unscored", "no_direct_hold")
        },
        paired_days=len(pairs),
        formal_delta_ns=sum(r["formal_delta_ns"] for r in pairs) if pairs else None,
        failure_delta_ns=sum(r["failure_delta_ns"] for r in pairs) if pairs else None,
        actual_savings_ns=None,
        service_evidence=False,
        quality_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


def _read(pair):
    path, pin = pair
    data = workload._load(path)
    require(digest(data) == pin, "different independently pinned replay input")
    return data


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--day", action="append", nargs=2, metavar=("JSON", "SHA256"), required=True)
    cli.add_argument("--outcome", action="append", nargs=2, metavar=("JSON", "SHA256"), default=[])
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    # Open follow-up records only after all dated decisions have been reconstructed.
    report = measure([_read(pair) for pair in args.day], (_read(pair) for pair in args.outcome))
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, sort_keys=True, indent=2, allow_nan=False)
    print(
        json.dumps(
            dict(
                counts=report["counts"],
                paired_days=report["paired_days"],
                report_sha256=digest(report),
            ),
            sort_keys=True,
        )
    )
