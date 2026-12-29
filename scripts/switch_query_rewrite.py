"""Prepare and replay the maintainer's fixed-batch query-rewrite performance matrix."""

import argparse
import hashlib
import json
from pathlib import Path

import switch_rewrite_metrics as metrics
import switch_rewrite_task as task
from switch_trial import digest, require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/query_rewrite/query_rewrite.jsonl"
SHA256 = "a7a1c93be3a64843d2a4e316f39fbe1bd2c9d4bc7b8bb28776d121e0154b056e"
ROWS = 357
COMMON = 320
SCHEMA = "switch-rewrite-plan/v1"


def _unique(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate JSON field")
    return result


def _load(path):
    with Path(path).open("r", encoding="utf-8-sig") as src:
        return json.load(src, object_pairs_hook=_unique)


def corpus(path=DATA):
    """Preserve CRLF input identity, raw ChatML, repeated questions and physical line numbers."""
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SHA256, "query_rewrite file SHA256 mismatch")
    lines = raw.splitlines()
    require(len(lines) == ROWS, "unexpected query_rewrite length")
    prompts = {}
    for i, line in enumerate(lines, start=1):
        row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
        text = row["question"]
        require(
            set(row) == {"question", "answer"}
            and row["answer"] == ""
            and text.startswith("<|im_start|>system")
            and text.endswith("<|im_start|>assistant"),
            "unexpected ChatML record or label",
        )
        prompts[digest([SHA256, i])] = text
    return prompts


def _workload(prompts):
    keys = list(prompts)
    schedule, tail = [], []
    for n in metrics.WIDTHS:
        main = [keys[j : j + n] for j in range(0, COMMON, n)]
        pad = -(ROWS - COMMON) % n
        remainder = keys[COMMON:] + keys[:pad]
        schedule.append(dict(batch=n, groups=main))
        tail.append(
            dict(
                batch=n,
                groups=[remainder[j : j + n] for j in range(0, len(remainder), n)],
                padding=pad,
            )
        )
    return dict(
        schema=SCHEMA,
        workload="query_rewrite",
        dataset_sha256=SHA256,
        prompts={k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in prompts.items()},
        batches=schedule,
        coverage=tail,
        prompt_format="raw_chatml",
        apply_chat_template=False,
        add_special_tokens=False,
        prefix_cache=False,
        arrival_mode="fixed_batch",
        temperature=0,
        seed=0,
        ignore_eos=False,
        quality_reference=False,
        deployment_permitted=False,
        device_requested=False,
    )


def _matrix(*comparisons):
    """Keep the two paired measurements separate, including their two optimized arms."""
    rows = [
        dict(
            batch=width,
            required_main=COMMON,
            required_tail=ROWS - COMMON,
            padding=-(ROWS - COMMON) % width,
            new_native=dict(status="unmeasured"),
            old_best=dict(status="unmeasured"),
        )
        for width in metrics.WIDTHS
    ]
    for primary, tail in comparisons:
        control = primary["control"]
        require(
            control == tail["control"] and tail["main_sha256"] == primary["receipt_sha256"],
            "mismatched matrix receipts",
        )
        for row, main, extra in zip(rows, primary["batches"], tail["batches"]):
            require(
                row["batch"] == main["batch"] == extra["batch"]
                and extra["padding"] == row["padding"],
                "wrong matrix width or padding",
            )
            if primary["diagnostic_only"] or not primary["rank_steps_checked"]:
                row[control]["reason"] = "diagnostic_only"
                continue
            row[control] = dict(
                status="measured",
                main_rows=COMMON,
                tail_rows=ROWS - COMMON,
                main_reasons=main["reasons"],
                tail_reasons=extra["reasons"],
                same_tokenizer=main["same_tokenizer"],
                candidate_over_control=main["candidate_over_control"],
                arms={
                    name: dict(
                        median=arm["median"],
                        max_over_min=arm["max_over_min"],
                        peak_bytes=arm["peak_bytes"],
                    )
                    for name, arm in main["arms"].items()
                },
            )
    return rows


def inspect(path=DATA):
    prompts = corpus(path)
    design = _workload(prompts)
    return dict(
        workload=design["workload"],
        dataset_sha256=SHA256,
        workload_sha256=digest(design),
        rows=len(prompts),
        distinct=len(set(prompts.values())),
        answer_labels=0,
        engine_rank_steps_required=True,
        prompt_format=design["prompt_format"],
        prefix_cache=False,
        timing_measured=False,
        fixed_batch_matrix=_matrix(),
        device_requested=False,
        deployment_permitted=False,
        batches=[
            dict(
                batch=c["batch"],
                main_requests=COMMON,
                main_batches=len(c["groups"]),
                coverage_requests=ROWS - COMMON,
                coverage_batches=len(t["groups"]),
                padding=t["padding"],
                all_requests=ROWS,
            )
            for c, t in zip(design["batches"], design["coverage"])
        ],
    )


def plan(arms, *, path=DATA, scope="offline_engine", max_tokens=512, repeats=3, warmups=1):
    """A trusted caller freezes actual model, tokenizer, runtime and topology digests."""
    require(scope in ("offline_engine", "cpu_diagnostic", "fixture"), "invalid rewrite scope")
    require(
        type(max_tokens) is int
        and 1 <= max_tokens <= 2**31 - 1
        and type(repeats) is int
        and 3 <= repeats <= 10
        and type(warmups) is int
        and 1 <= warmups <= 10,
        "rewrite protocol limits",
    )
    result = dict(
        _workload(corpus(path)),
        scope=scope,
        arms=arms,
        warmups=warmups,
        repeats=repeats,
        max_tokens=max_tokens,
    )
    for section in ("batches", "coverage"):
        metrics.check_plan(result, section)
    return result


def check(plan_data, path=DATA):
    expected = plan(
        plan_data["arms"],
        path=path,
        scope=plan_data["scope"],
        max_tokens=plan_data["max_tokens"],
        repeats=plan_data["repeats"],
        warmups=plan_data["warmups"],
    )
    base = {k: v for k, v in plan_data.items() if k != "preflight"}
    require(digest(base) == digest(expected), "query_rewrite inputs or protocol drift")
    if "preflight" in plan_data:
        import switch_rewrite_preflight

        switch_rewrite_preflight.check(plan_data)


def collect(
    plan_data,
    activate,
    *,
    path=DATA,
    section="batches",
    main=None,
    prior=None,
    prior_coverage=None,
    timeout_s=120,
    blocked=(),
    _previous_runs=None,
):
    """Only for an independently authorized, caller-owned engine. Never starts an endpoint."""
    import switch_rewrite_capture

    check(plan_data, path)
    return switch_rewrite_capture.capture(
        plan_data,
        corpus(path),
        activate,
        section=section,
        main=main,
        prior=prior,
        prior_coverage=prior_coverage,
        timeout_s=timeout_s,
        blocked=blocked,
        _previous_runs=_previous_runs,
    )


def verify(plan_data, receipt, *, path=DATA, prior=None, section="batches"):
    check(plan_data, path)
    return metrics.verify(plan_data, receipt, prior=prior, section=section)


def _require_front(plan_data, main, coverage, *, replay=False):
    require(
        type(main) is dict and type(coverage) is dict,
        "both new-model receipts required before old_best",
    )
    report = metrics.verify(plan_data, main)
    tail = metrics.verify_coverage(plan_data, main, coverage)
    _require_front_checks(plan_data, report, tail, replay=replay)
    return report, tail


def _require_front_checks(plan_data, report, tail, *, replay=False):
    """Apply the same verified first-stage criteria at activation and report time."""
    require(
        (plan_data["scope"] == "offline_engine" or (replay and plan_data["scope"] == "fixture"))
        and report["front_gate"]
        and tail["combined_output_consistent"]
        and tail["combined_all_nonempty_stops"],
        "new-model fixed-batch checks failed",
    )


def report(
    plan_data, main, coverage, *, path=DATA, prior=None, prior_coverage=None, accounting=None
):
    """Only paired records from the complete corpus count as a switch benchmark."""
    check(plan_data, path)
    comparisons = []
    if prior is not None or prior_coverage is not None:
        comparisons.append(_require_front(plan_data, prior, prior_coverage, replay=True))
    primary = metrics.verify(plan_data, main, prior=prior)
    tail = metrics.verify_coverage(
        plan_data, main, coverage, prior=prior, prior_coverage=prior_coverage
    )
    valid = tail["combined_output_consistent"] and tail["combined_all_nonempty_stops"]
    cross = None
    if accounting is not None:
        import switch_rewrite_budget as budget

        chain = ([prior, prior_coverage] if prior is not None else []) + [main, coverage]
        bill = budget.account(plan_data, receipts=chain, **accounting)
        cross = dict(
            bill["separation"],
            account_sha256=digest(bill),
            budget_reasons=bill["reasons"],
            shortfall_ns=bill["shortfall_ns"],
            task=bill["task"],
        )
    return dict(
        schema="switch-rewrite-report/v1",
        dataset_sha256=SHA256,
        plan_sha256=digest(plan_data),
        scope=plan_data["scope"],
        fixed_batches=list(metrics.WIDTHS),
        fixed_batch_matrix=_matrix(*comparisons, (primary, tail)),
        rows_per_width=tail["covered_requests"],
        preflight_sha256=digest(plan_data["preflight"]) if "preflight" in plan_data else None,
        primary=primary,
        coverage=tail,
        valid_outputs=valid,
        separation=cross,
        rank_steps_checked=primary["rank_steps_checked"] and tail["rank_steps_checked"],
        ready_for_old_best=primary["front_gate"]
        and valid
        and plan_data["scope"] == "offline_engine"
        and cross is not None
        and cross["task"] is not None
        and not cross["budget_reasons"],
        service_evidence=False,
        quality_evidence=False,
        deployment_permitted=False,
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=DATA)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("inspect")
    encode = sub.add_parser("tokenize", help="verify one local tokenizer on all original prompts")
    encode.add_argument("directory", type=Path)
    freeze = sub.add_parser("plan")
    freeze.add_argument("--arms", required=True, type=Path)
    freeze.add_argument("--out", required=True, type=Path)
    freeze.add_argument("--max-tokens", type=int, default=512)
    freeze.add_argument("--repeats", type=int, default=3)
    freeze.add_argument("--warmups", type=int, default=1)
    prep = sub.add_parser(
        "preflight", help="verify local tokenizers, planner capacities and optional weights"
    )
    prep.add_argument("plan", type=Path)
    prep.add_argument("--profiles", required=True, type=Path)
    prep.add_argument("--new", required=True, type=Path)
    prep.add_argument("--old", required=True, type=Path)
    prep.add_argument("--verify-weights", action="store_true")
    prep.add_argument("--out", required=True, type=Path)
    replay = sub.add_parser("verify")
    replay.add_argument("plan", type=Path)
    replay.add_argument("receipt", type=Path)
    replay.add_argument("--prior", type=Path)
    replay.add_argument("--section", choices=("batches", "coverage"), default="batches")
    full = sub.add_parser("report", help="verify the complete 357-row comparison")
    full.add_argument("plan", type=Path)
    full.add_argument("main", type=Path)
    full.add_argument("coverage", type=Path)
    full.add_argument("--prior", type=Path)
    full.add_argument("--prior-coverage", type=Path)
    full.add_argument(
        "--history-out", type=Path, help="write a private, unreviewed observation from originals"
    )
    full.add_argument("--price", type=Path)
    full.add_argument("--limit-ns", type=int)
    full.add_argument("--ledger", type=Path)
    full.add_argument("--failures", type=Path)
    full.add_argument("--decision", type=Path)
    full.add_argument("--diagnostic", type=Path)
    full.add_argument("--diagnostic-sha256")
    full.add_argument("--diagnostic-model", type=Path)
    task.arguments(full)
    args = cli.parse_args(argv)
    if args.action == "inspect":
        result = inspect(args.dataset)
    elif args.action == "tokenize":
        from switch_rewrite_preflight import describe
        import switch_rewrite_tokenizer

        result = dict(
            describe(switch_rewrite_tokenizer.inspect(args.directory, corpus(args.dataset))),
            dataset_sha256=SHA256,
        )
    elif args.action == "preflight":
        import switch_rewrite_preflight as prep

        frozen = prep.prepare(
            _load(args.plan),
            _load(args.profiles),
            new=args.new,
            old=args.old,
            verify_weights=args.verify_weights,
            path=args.dataset,
        )
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(frozen, out, allow_nan=False, indent=2)
        result = prep.summary(frozen)
    elif args.action == "plan":
        frozen = plan(
            _load(args.arms),
            path=args.dataset,
            max_tokens=args.max_tokens,
            repeats=args.repeats,
            warmups=args.warmups,
        )
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(frozen, out, allow_nan=False, indent=2)
        result = dict(inspect(args.dataset), plan_sha256=digest(frozen))
    elif args.action == "report":
        accounting = None
        if any(
            v is not None
            for v in (
                args.price,
                args.limit_ns,
                args.ledger,
                args.failures,
                args.decision,
                args.diagnostic,
                args.diagnostic_sha256,
                args.diagnostic_model,
                args.task_manifest,
                args.history_reserves,
                args.task_sha256,
                args.screen_ledger,
                args.task_journal,
                args.task_clock,
                args.task_clock_sha256,
            )
        ):
            require(
                args.price and args.ledger and args.limit_ns is not None,
                "paired accounting requires price, limit and ledger",
            )
            accounting = dict(
                price=_load(args.price),
                limit_ns=args.limit_ns,
                ledger=_load(args.ledger),
                failures=_load(args.failures) if args.failures else None,
                decision=_load(args.decision) if args.decision else None,
                diagnostic=args.diagnostic,
                diagnostic_sha256=args.diagnostic_sha256,
                diagnostic_model=args.diagnostic_model,
                **task.inputs(args, _load),
            )
        plan_data = _load(args.plan)
        originals = [_load(args.main), _load(args.coverage)]
        options = dict(
            path=args.dataset,
            prior=_load(args.prior) if args.prior else None,
            prior_coverage=_load(args.prior_coverage) if args.prior_coverage else None,
            accounting=accounting,
        )
        if args.history_out is None:
            result = report(plan_data, *originals, **options)
        else:
            import switch_rewrite_history

            result, record = switch_rewrite_history.observe(plan_data, *originals, **options)
            with args.history_out.open("x", encoding="utf-8") as dst:
                json.dump(record, dst, indent=2, allow_nan=False)
            result["observation_sha256"] = digest(record)
    else:
        result = verify(
            _load(args.plan),
            _load(args.receipt),
            path=args.dataset,
            prior=_load(args.prior) if args.prior else None,
            section=args.section,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
