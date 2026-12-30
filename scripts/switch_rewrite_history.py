"""Independently reviewed, exact-plan recall for the fixed-width validation workload.

A receipt-backed observation can defer the same experiment. It cannot grant an
accuracy pass, certify a hardware measurement or seed a service predictor.
"""

import switch_query_rewrite as workload
import switch_rewrite_metrics as metrics
import switch_rewrite_cutoff as cutoff
import switch_rewrite_separation as separation
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha, _finite

SCHEMA = "switch-rewrite-observation/v1"
LIMIT = 128
_FIELDS = (
    "schema scope dataset_sha256 plan_sha256 report_sha256 account_sha256 task_sha256 "
    "charged_ns control receipts proofs groups valid_outputs same_tokenizer batches "
    "review_code_sha256"
)
_PREVIOUS = "c23b245be86962d1553c9b71bb2c07918eed28041d5550cb434b6703f6842374"
_UNCOSTED = "67279022e0af96c68aa4e1edeae6b66540aa5f2db9b1cba653b00994f95c9bae"
_MEDIAN_ONLY = "efd644562a5416301bc1d917a62369b9af1883e92e7cce0fb80a6dfa2e27db5a"
_RATES_ONLY = "858c1523b649c11559856702013bc9d3820307ab71bfc6f15c7cdc810b09307d"


def _fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), "invalid history fields")


def _version():
    return digest(
        [
            script_id("switch_" + name + ".py")
            for name in ("rewrite_history", "rewrite_metrics", "pair_risk")
        ]
    )


def observe(
    plan, main, coverage, *, accounting, prior=None, prior_coverage=None, path=workload.DATA
):
    """Emit a private review input. Never accept a saved report in place of originals."""
    require(
        plan["scope"] in ("offline_engine", "fixture")
        and type(accounting) is dict
        and accounting.get("task_manifest") is not None
        and bound_sha(accounting.get("task_sha256"))
        and accounting.get("ledger") is not None,
        "need the pinned original task and closed benchmark leases",
    )
    report = workload.report(
        plan,
        main,
        coverage,
        path=path,
        prior=prior,
        prior_coverage=prior_coverage,
        accounting=accounting,
    )
    primary, tail, cross = report["primary"], report["coverage"], report["separation"]
    task = cross["task"]
    control = primary["control"]
    second = control == metrics.INCUMBENT
    fixture = plan["scope"] == "fixture"
    allowed = {"front_failed", "invalid_outputs"}
    if fixture:
        allowed.add("diagnostic_only")
    require(
        report["rows_per_width"] == workload.ROWS
        and report["rank_steps_checked"]
        and plan["preflight"]["engine_inputs_checked"] is (not fixture)
        and not cross["unbound_benchmark_releases"]
        and tail["full_chain"] is second
        and task is not None
        and task["manifest_sha256"] == accounting["task_sha256"]
        and not task["reasons"]
        and not cross["shortfall_ns"]
        and set(cross["budget_reasons"]) <= allowed,
        "need all fixed batches, rank steps and a reconciled task without budget gaps",
    )
    receipts = ([prior, prior_coverage] if second else []) + [main, coverage]
    executions = separation.Executions()
    executions.formal(receipts, accounting["ledger"], accounting.get("failures"), groups=True)
    rows = []
    for row in primary["batches"]:
        reasons = row["reasons"]
        rows.append(
            dict(
                batch=row["batch"],
                ratios=row["candidate_over_control"],
                # Preserve the sign even when 1 + a tiny loss rounds to 1.
                pooled_margins={
                    key: item[field] if item else None
                    for panel, field in (
                        ("pooled", "throughput_margin"),
                        ("pooled_latency", "latency_margin"),
                    )
                    for key, item in row[panel].items()
                },
                stable=all(
                    code.startswith(("regression.", "pooled_regression.")) for code in reasons
                ),
            )
        )
    record = dict(
        schema=SCHEMA,
        clock_sha256=accounting["task_manifest"]["clock_sha256"],
        released_ns=max(lease["end_ns"] for lease in accounting["task_manifest"]["leases"]),
        scope=plan["scope"],
        dataset_sha256=workload.SHA256,
        plan_sha256=report["plan_sha256"],
        report_sha256=digest(report),
        account_sha256=cross["account_sha256"],
        task_sha256=task["manifest_sha256"],
        charged_ns=task["charged_ns"],
        section_costs=cross["section_costs"],
        control=control,
        receipts=[digest(r) for r in receipts],
        proofs=sorted(map(separation.fingerprint, executions.ids | executions.aliases)),
        groups=sorted(executions.groups),
        valid_outputs=report["valid_outputs"],
        same_tokenizer=primary["batches"][0]["same_tokenizer"],
        batches=rows,
        review_code_sha256=_version(),
    )
    return report, record


def _regressions(record):
    rows = record["batches"]
    version = record["review_code_sha256"]
    keys = (
        metrics._METRICS
        if version == _version()
        else metrics._RATES
        if version == _RATES_ONLY
        else ()
    )
    require(type(rows) is list and len(rows) == len(metrics.WIDTHS), "missing fixed batch")
    flags = []
    for width, row in zip(metrics.WIDTHS, rows):
        _fields(row, "batch ratios stable" + (" pooled_margins" if keys else ""))
        if keys:
            _fields(row["pooled_margins"], " ".join(keys))
        require(
            type(row["stable"]) is bool and type(row["batch"]) is int and row["batch"] == width,
            "wrong batch width or stability",
        )
        ratios = row["ratios"]
        _fields(ratios, " ".join(metrics._METRICS))
        for name in metrics._METRICS:
            pooled_loss = False
            ratio = ratios[name]
            comparable = record["same_tokenizer"] or name in (
                "requests_per_s",
                "ttft_p95_ms",
                "e2e_p95_ms",
            )
            if not comparable:
                require(ratio is None, "incomparable token metric in history")
                if name in keys:
                    require(row["pooled_margins"][name] is None, "incomparable pooled metric")
                continue
            if name in keys:
                total = row["pooled_margins"][name]
                require(
                    (total is None and not row["stable"])
                    or (_finite(total) and (total >= -1 if name in metrics._RATES else total <= 1)),
                    "invalid pooled margin in history",
                )
                pooled_loss = total is not None and total < 0
            if ratio is None:
                require(not row["stable"], "missing stable metric")
                continue
            require(_finite(ratio) and ratio >= 0, "invalid ratio in history")
            if (
                record["valid_outputs"]
                and row["stable"]
                and (pooled_loss or (ratio < 1 if name in metrics._RATES else ratio > 1))
            ):
                flags.append(f"{record['control']}.batch{width}.regression.{name}")
    return flags


def _check_costs(record):
    """Keep closed receipts, aborts and non-benchmark charges disjoint."""
    data = record["section_costs"]
    _fields(data, "closed_ns failed_ns other_ns")
    closed, failed, other = data["closed_ns"], data["failed_ns"], data["other_ns"]
    require(
        type(closed) is list
        and len(closed) == len(record["receipts"])
        and all(type(n) is int and n > 0 for n in closed)
        and type(failed) is list
        and len(failed) == 4
        and all(type(n) is int and n >= 0 for n in failed)
        and not any(failed[len(closed) + 1 :])
        and type(other) is int
        and other >= 0
        and sum(closed) + sum(failed) + other == record["charged_ns"],
        "invalid historical section costs",
    )


def _checked(entry, claimed):
    _fields(entry, "observation review review_sha256" + (" quality" if "quality" in entry else ""))
    record, review, pin = entry["observation"], entry["review"], entry["review_sha256"]
    version = record.get("review_code_sha256")
    legacy, costed = version == _PREVIOUS, version in (_MEDIAN_ONLY, _RATES_ONLY, _version())
    fields = _FIELDS if legacy else _FIELDS + " clock_sha256 released_ns"
    _fields(record, fields + (" section_costs" if costed else ""))
    cutoff.validate(review)
    if not legacy:
        require(
            bound_sha(record["clock_sha256"])
            and type(record["released_ns"]) is int
            and record["released_ns"] > 0,
            "missing benchmark release",
        )
    require(
        bound_sha(pin)
        and digest(review) == pin
        and digest(record) == review["observation_sha256"]
        and bound_sha(review["reviewer_sha256"])
        and review["disposition"] in ("retain", "defer"),
        "missing or changed independent review",
    )
    control = record["control"]
    require(
        record["schema"] == SCHEMA
        and record["dataset_sha256"] == workload.SHA256
        and record["scope"] in ("offline_engine", "fixture")
        and (legacy or version == _UNCOSTED or costed)
        and control in (metrics.CONTROL, metrics.INCUMBENT)
        and type(record["valid_outputs"]) is bool
        and type(record["same_tokenizer"]) is bool
        and (control != metrics.CONTROL or record["same_tokenizer"])
        and type(record["charged_ns"]) is int
        and record["charged_ns"] > 0
        and type(record["receipts"]) is list
        and len(record["receipts"]) == (2 if control == metrics.CONTROL else 4)
        and all(type(record[k]) is list and record[k] for k in ("proofs", "groups")),
        "unbound or incomplete fixed-batch observation",
    )
    if costed:
        _check_costs(record)
    flags = _regressions(record)
    rejection = review["quality_rejection_sha256"]
    identities = [
        pin,
        review["observation_sha256"],
        record["task_sha256"],
        record["account_sha256"],
        record["report_sha256"],
        *record["receipts"],
        *record["proofs"],
        *record["groups"],
    ]
    if rejection is not None:
        require(
            not legacy
            and bound_sha(rejection)
            and type(entry.get("quality")) is dict
            and digest(entry["quality"]) == rejection,
            "need a replayed independent quality rejection",
        )
        identities.append(rejection)
    else:
        require("quality" not in entry, "unbound quality proof")
    for value in identities:
        require(
            bound_sha(value) and value not in claimed, "invalid or repeated historical evidence"
        )
        claimed.add(value)
    require(bound_sha(record["plan_sha256"]), "missing historical plan")
    return flags


def recall(reviews, quotes, entries):
    """Only explicit, independently pinned deferrals can remove a candidate.

    Exact plan includes the actual data, settings, workloads, rank topology,
    runtime, two controls, weights and tokenizer. Pricing and budgets may change.
    """
    require(type(reviews) is list and 1 <= len(reviews) <= LIMIT, "invalid review count")
    lookup = {quote["plan_sha256"]: key for key, quote in quotes.items()}
    plans = {digest(entry["plan"]): entry["plan"] for entry in entries}
    scopes = {entry["plan"]["scope"] for entry in entries}
    require(len(scopes) == 1, "mixed historical scope")
    claimed, held, rows = set(), {}, []
    for entry in reviews:
        flags = _checked(entry, claimed)
        record, review = entry["observation"], entry["review"]
        require(record["scope"] in scopes, "fixture and engine histories cannot mix")
        key = lookup.get(record["plan_sha256"])
        quality_failures = {}
        if "quality" in entry:
            import switch_rewrite_quality as quality

            proof = entry["quality"]
            quality_failures = quality.rejection(
                proof, record, review, plans.get(record["plan_sha256"])
            )
            require(claimed.isdisjoint(proof["proofs"]), "reused quality execution in history")
            claimed.update(proof["proofs"])
            flags.append("independent_quality_rejection")
        require(review["disposition"] != "defer" or flags, "no stable decline or quality rejection")
        if key is not None:
            plan = plans[record["plan_sha256"]]
            arms = plan["arms"]
            same = (
                arms[record["control"]]["tokenizer_sha256"]
                == arms[metrics.CANDIDATE]["tokenizer_sha256"]
            )
            require(
                record["same_tokenizer"] is same
                and (record["scope"] == "fixture" or quotes[key]["engine_inputs_checked"]),
                "history has different tokenizer or incomplete engine preflight",
            )
        status = "different_plan" if key is None else review["disposition"]
        if status == "defer":
            held.setdefault(key, set()).update(flags)
        rows.append(
            dict(
                candidate=key,
                status=status,
                control=record["control"],
                observation_sha256=review["observation_sha256"],
                review_sha256=entry["review_sha256"],
                reasons=flags,
                **({"quality_failures": quality_failures} if quality_failures else {}),
                charged_ns=record["charged_ns"],
            )
        )
    return dict(
        scope=next(iter(scopes)),
        records=rows,
        held={key: sorted(reasons) for key, reasons in held.items()},
        service_evidence=False,
        quality_evidence=False,
        deployment_permitted=False,
    )


def protect(quote, amounts, reviews):
    """Reserve the largest historical debit plus the still-unrun current quote.

    Apply only after recall() verifies all visible records. A prefix is one
    observation, never a sum of unrelated maxima from different experiments.
    """
    base = quote["total_ns"]
    require(len(amounts) == 4 and sum(amounts) == base, "different four-section quote")
    peak = base
    detail = None
    matched = full = 0
    for item in reviews:
        row = item["observation"]
        if row["plan_sha256"] != quote["plan_sha256"] or "section_costs" not in row:
            continue
        data = row["section_costs"]
        closed, failed = data["closed_ns"], data["failed_ns"]
        matched += 1
        full += int(len(closed) == 4)
        for i in range(len(closed) + 1):
            # At admission i the earlier attempts at i have already failed.
            paid, lost, remaining = sum(closed[:i]), sum(failed[: i + 1]), sum(amounts[i:])
            if paid + lost + remaining > peak:
                peak = paid + lost + remaining
                detail = dict(
                    after_sections=i, closed_ns=paid, failure_ns=lost, remaining_ns=remaining
                )
    quote["history_reserve"] = dict(
        matched=matched, full=full, base_ns=base, margin_ns=peak - base, peak=detail
    )
    quote["total_ns"] = peak


class PriorExecutions:
    """Keep resource and execution fingerprints out of the public screen report."""

    def __init__(self, book):
        self.quotes = book.get("quotes", {})
        self.proofs = set()
        self.groups = set()
        for item in book["reviews"]:
            self.proofs.update(item["observation"]["proofs"])
            if "quality" in item:
                self.proofs.update(item["quality"]["proofs"])
            self.groups.update(item["observation"]["groups"])

    def check(self, ids, *, fingerprints=(), groups=()):
        require(
            self.proofs.isdisjoint(map(separation.fingerprint, ids))
            and self.proofs.isdisjoint(fingerprints)
            and self.groups.isdisjoint(groups),
            "reused a previous fixed-batch execution",
        )

    def audit(self, inventory):
        self.check(inventory["screens"])
        for key in ("profile", "formal"):
            index = inventory[key]
            self.check(index.ids | index.aliases, groups=index.groups)
