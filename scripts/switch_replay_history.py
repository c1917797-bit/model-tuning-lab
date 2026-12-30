"""Audit only the six archived HYPIC summaries. Never dereference their links.

The old scheduler limit prevented replay. Its diagnostic run is charged but
not a valid treatment. The later panel has only one explicit hot-path flag.
Neither archive supplies a present-day service label or a complete lease.
"""

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, pstdev

from switch_hypic import physical_tokens
from switch_trial import require


ROOT = Path(__file__).resolve().parents[1]
FOLDER = Path(".agents/workstreams/WS-20260904-qwen38-dense-paper-to-ascend")
FILE = "hypic-formal-npu4-7-tp4"
IDS = {
    16384: "hypic-qwen36-formal-npu4-7-tp4-20260906",
    40960: "hypic-qwen36-formal-npu4-7-tp4-budget40960-20260906",
}
WORK = dict(
    input_tokens=32768,
    shared_prefix_tokens=16384,
    output_tokens=1024,
    requests=40,
    concurrency=16,
    warmup_requests=2,
    ignore_eos=True,
    repetitions_per_arm=3,
)
QUALITY = {"longbenchv2": 127, "gsm8k": 1319}
KEYS = dict(
    duration="duration_s",
    ttft="ttft_ms",
    tpot="tpot_ms",
    output_throughput="output_tokens_per_second",
)


def _match(record, **fields):
    for k, v in fields.items():
        require(
            type(record[k]) is type(v) and record[k] == v, "inconsistent historical field: " + k
        )


def _close(value, expected):
    require(
        type(value) in (float, int)
        and math.isfinite(value)
        and abs(value - expected) <= max(1e-12, 8 * math.ulp(expected)),
        "inconsistent historical measurement",
    )


def _unique(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate history field")
    return result


def _load(root, limit):
    pin = {}
    inputs = []
    for role in ("experiment", "evidence", "decision"):
        file = root / FOLDER / (role + "-" + FILE + ("-b40960" if limit == 40960 else "") + ".json")
        require(
            not file.is_symlink() and file.resolve().is_relative_to(root.resolve()),
            "nonlocal history",
        )
        raw = file.read_bytes()
        pin[role] = hashlib.sha256(raw).hexdigest()
        doc = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
        _match(doc, schema="paper-to-ascend-" + role + "/v1")
        require(
            doc["decision_id" if role == "decision" else "experiment_id"] == IDS[limit],
            "different archived panel",
        )
        inputs.append(doc)
    return (*inputs, pin)


def _arm(archive, new, treatment):
    diagnostic = treatment and not new
    performance = {} if diagnostic else archive["performance"]
    raw = [archive] if diagnostic else performance["runs"]
    require(
        type(raw) is list and len(raw) == (1 if diagnostic else 3), "incomplete archived clocks"
    )
    keys = dict(
        duration_s="duration_s",
        ttft_ms="ttft_mean_ms",
        tpot_ms="tpot_weighted_ms" if new else "tpot_mean_ms",
        output_tokens_per_second="output_tokens_per_second",
    )
    runs = []
    for i, row in enumerate(raw, 1):
        if not diagnostic:
            _match(row, run=i)
        if new or treatment:
            _match(row, requests=40, successful=40, failed=0)
            if new and treatment:
                _match(row, fixed_output_verified=True)
            else:
                _match(row, fixed_output_tokens=1024)
                if new:
                    _match(row, fixed_output_requests=40)
        else:
            require(
                not ({"requests", "successful", "failed"} & row.keys()),
                "unexpected old success data",
            )
        if treatment and i == 1:
            _match(row, hot_path_verified=new)
        else:
            require("hot_path_verified" not in row, "unexpected hot-path assertion")
        values = {k: row[field] for k, field in keys.items()}
        require(
            all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values.values()),
            "invalid historical clocks",
        )
        _close(values["duration_s"] * values["output_tokens_per_second"], 40 * 1024)
        runs.append(
            dict(
                run=i,
                successful=row.get("successful"),
                failed=row.get("failed"),
                hot_path_verified=row.get("hot_path_verified"),
                **values,
            )
        )
    means = {k: mean(r[k] for r in runs) for k in keys}
    if not diagnostic:
        for k, field in keys.items():
            _close(performance["mean"][field], means[k])
    return dict(
        runs=runs, mean=means, timed_card_seconds=4 * math.fsum(r["duration_s"] for r in runs)
    )


def _quality_values(records, n, progress=None):
    require(len(records) == 3, "missing quality run")
    values = []
    for i, r in enumerate(records, 1):
        _match(r, requests=n, failed=0)
        require(type(r["correct"]) is int and 0 <= r["correct"] <= n, "invalid quality count")
        pct = r["correct"] * 100 / n
        _close(r["accuracy_pct"], pct)
        if progress is None:
            _match(r, run=i)
            if "successful" in r:
                _match(r, successful=n)
        else:
            _match(
                r,
                successful=n,
                unique_indexes=n,
                unique_response_sha256=n,
                summary_details_hash_match=True,
            )
            finish = r["finish_reasons"]
            require(
                set(finish) == {"stop", "length"}
                and all(type(x) is int and x >= 0 for x in finish.values())
                and sum(finish.values()) == n,
                "inconsistent quality finishes",
            )
            archived = progress[i - 1]
            _match(archived, requests=n, successful=n, failed=0, correct=r["correct"])
            _close(archived["accuracy_pct"], pct)
        values.append(pct)
    return values


def _quality(exp, ev, decision):
    result = {}
    p = exp["progress"]
    for name, n in QUALITY.items():
        samples = {}
        for arm in ("baseline", "treatment"):
            table = ev[arm]["quality"][name]
            keys = ["run1", "run2", "run3"]
            require(
                set(table) == set(keys + ([] if arm == "baseline" else ["aggregate"])),
                "wrong quality runs",
            )
            samples[arm] = _quality_values(
                [table[k] for k in keys], n, [p[arm + "_" + name + "_" + k] for k in keys]
            )
        b, t = samples["baseline"], samples["treatment"]
        summary = dict(
            baseline_mean_pct=mean(b),
            treatment_mean_pct=mean(t),
            delta_pp=mean(t) - mean(b),
            baseline_range_pp=max(b) - min(b),
        )
        for key, value in summary.items():
            _close(decision["quality"][name][key], value)
        aggregate = ev["treatment"]["quality"][name]["aggregate"]
        for item in (aggregate, p["treatment_" + name + "_aggregate"]):
            _close(item["mean_accuracy_pct"], summary["treatment_mean_pct"])
            _close(item["delta_vs_baseline_pp"], summary["delta_pp"])
            if item is aggregate or name == "gsm8k":
                _close(item["baseline_range_pp"], summary["baseline_range_pp"])
                _match(
                    item,
                    within_baseline_range=abs(summary["delta_pp"]) <= summary["baseline_range_pp"],
                )
        result[name] = dict(**summary, requests_per_run=n, rounds_per_arm=3)
    return result


def _check_repeat(exp, ev, decision, delta):
    p = exp["progress"]
    _match(p, accepted_units=18, expected_units=18, last_verified_at=ev["last_verified_at"])
    _match(ev["final_audit"], ok=True, accepted_units=18, expected_units=18, errors=[])
    _match(decision["evidence"], accepted_units=18, expected_units=18, audit_errors=[])
    for side in ("baseline", "treatment"):
        _match(ev[side], status="complete", accepted_units=9)
    _match(ev["treatment"], required_hot_path_gate=True)
    require("verified_hot_requests" not in ev["treatment"], "unexpected aggregate replay count")
    performance = ev["treatment"]["performance"]
    progress = p["treatment_performance"]
    require(len(progress["runs"]) == 3, "incomplete performance progress")
    for run, other in zip(performance["runs"], progress["runs"]):
        _match(other, **{k: v for k, v in run.items() if k != "requests"})
        require(
            ("hot_path_verified" in run) == ("hot_path_verified" in other), "unexpected hot path"
        )
    for k, v in performance["mean"].items():
        _close(progress["mean"][k], v)
    for k, v in delta.items():
        for table in (
            progress["delta_pct"],
            performance["delta_pct"],
            decision["historical_comparison"]["current_delta_pct"],
        ):
            _close(table[k], v)
    return _quality(exp, ev, decision)


def _panel(root, limit, minimum):
    exp, ev, decision, pins = _load(root, limit)
    new = limit == 40960
    target = exp["current_target"]
    _match(
        target,
        accelerator="4x Ascend 910B4",
        model="Qwen3.6-27B",
        tensor_parallel=4,
        hypic_version="0.8.5",
        hypic_commit="3ad0967589304cd8fc4e7cff02f48ecc6125c89f",
        image_id="sha256:660ce23a83574fdcd28ba126b07615829c06770c06fbdf6533f03cc4d90acdb1",
    )
    _match(exp["performance_ruler"], **WORK)
    _match(
        exp["quality_ruler"],
        datasets=["LongBench-v2", "GSM8K"],
        temperature=0,
        seed=0,
        thinking=False,
        max_output_tokens=1024,
        concurrency=32,
        repetitions_per_arm_and_dataset=3,
    )
    _match(
        exp["arms"],
        baseline="native prefix cache disabled; HYPIC disabled",
        treatment="native prefix cache disabled; HYPIC enabled",
        only_algorithm_switch="VLLM_ASCEND_HYPIC_ENABLE",
    )
    status = "complete" if new else "diagnostic-invalid-hot-path-budget-deadlock"
    for record in (exp, ev):
        _match(record, status=status)
    if new:
        _match(
            decision,
            status="complete",
            current_decision="adopt-for-the-frozen-qwen36-27b-tp4-workload-with-quality-guardrails",
        )
        _match(target, max_model_len=40960, max_num_batched_tokens=limit)
        _match(exp["performance_ruler"], minimum_physical_replay_tokens=minimum, seam_sink_tokens=8)
        _match(
            ev["configuration_evidence"],
            max_num_batched_tokens=limit,
            minimum_physical_replay_tokens=minimum,
            budget_gate_passed=True,
            same_budget_both_arms=True,
            old_16384_baseline_not_pooled=True,
        )
    else:
        _match(decision, status="iterate-invalid-hot-path", current_decision="no-decision")
        require(
            "quality" not in ev["treatment"]
            and "quality" not in decision
            and "max_num_batched_tokens" not in target,
            "unexpected old panel evidence",
        )
        _match(
            exp["outcome"],
            accepted_units=9,
            required_units=18,
            diagnostic_units_not_accepted=1,
            superseded_by=IDS[40960],
        )
        require(
            "max_num_batched_tokens=16384" in exp["outcome"]["root_cause"]
            and "16392 physical tokens" in exp["outcome"]["root_cause"]
            and "16392 tokens but max_num_batched_tokens was 16384" in ev["treatment"]["root_cause"]
            and "16384 scheduler budget" in decision["reason"]
            and "16392 physical replay" in decision["reason"],
            "inconsistent archived replay budget",
        )
        _match(
            ev["treatment"],
            status="diagnostic-run1-rejected",
            materialization_ready=True,
            verified_hot_requests=0,
            verified_skipped_tokens=0,
        )
        for k, n in QUALITY.items():
            data = ev["baseline"][k]
            values = _quality_values(data["runs"], n)
            if k == "longbenchv2":
                _close(data["mean_accuracy_pct"], mean(values))
                _close(data["range_pp"], max(values) - min(values))
                _close(data["population_stddev_pp"], pstdev(values))
    baseline = _arm(ev["baseline"], new, False)
    treatment = _arm(ev["treatment"], new, True)
    delta = {
        k: 100 * (treatment["mean"][field] / baseline["mean"][field] - 1)
        for k, field in KEYS.items()
    }
    quality = _check_repeat(exp, ev, decision, delta) if new else None
    return dict(
        max_num_batched_tokens=limit,
        replay_budget_margin=limit - minimum,
        budget_gate_passed=limit >= minimum,
        baseline=baseline,
        treatment=treatment,
        delta_pct=delta if new else None,
        quality=quality,
        tpot_statistic="weighted" if new else "mean",
        timed_card_seconds=baseline["timed_card_seconds"] + treatment["timed_card_seconds"],
        hot_path_verified=[r["hot_path_verified"] for r in treatment["runs"]],
        verified_hot_requests=ev["treatment"].get("verified_hot_requests"),
        hot_path_coverage_complete=False,
        historical_decision="conditional_adoption" if new else "invalid_hot_path",
        valid_paired_summary=new,
        verified_at=ev["last_verified_at"],
        source_sha256=pins,
    )


def audit(root=ROOT):
    """Report arithmetic on recorded performance intervals, excluding startup, warmup and quality."""
    minimum = physical_tokens(WORK["input_tokens"], WORK["shared_prefix_tokens"], 8)
    try:
        panels = {str(limit): _panel(Path(root), limit, minimum) for limit in IDS}
        times = [datetime.strptime(p["verified_at"], "%Y-%m-%dT%H:%M:%SZ") for p in panels.values()]
        require(
            times[0] < times[1] and all(t.strftime("%Y%m%d") == "20260906" for t in times),
            "inconsistent archived evidence dates",
        )
    except (OSError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
        raise ValueError("unreadable or incomplete archived panel") from exc
    return dict(
        schema="switch-replay-history/v1",
        model="Qwen3.6-27B",
        soc="Ascend910B4",
        tp=4,
        workload=dict(**WORK, seam_sink_tokens=8, minimum_physical_replay_tokens=minimum),
        panels=panels,
        cost_scope="performance_runs_only",
        reviewed_on=None,
        quality_scope="historical_dataset_means_only",
        raw_requests_verified=False,
        service_training=False,
        quality_accepted=False,
        device_requested=False,
        query_rewrite_measured=False,
        deployment_permitted=False,
    )


def example_case(history, *, mixed=False):
    """Project archived lengths onto the repository's synthetic shape fixture."""
    from switch_trial import digest

    case = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
    # No production weights, architecture, reference answers or timing labels
    # are supplied by these six summaries. Give the fixture its own identity.
    case["evidence"] = {"scope": "Synthetic capacity check only, no timing or service claims"}
    case["model"].update(
        name="replay-budget-fixture",
        config_sha256=digest(["fixture", case["model"]["structure"]]),
        weight_index_sha256=digest("no weights"),
    )
    w = history["workload"]
    n = w["concurrency"]
    work = dict(input_tokens=w["input_tokens"], output_tokens=w["output_tokens"], batch=n, weight=1)
    case["workloads"] = [work]
    base = case["baseline"]
    base.update(
        batch=n,
        concurrency=n,
        max_num_seqs=n,
        max_model_len=40960,
        kv_cache_gib=24,
        max_num_batched_tokens=40960,
    )
    case["space"] = {k: [v] for k, v in base.items()}
    floor = w["minimum_physical_replay_tokens"]
    case["space"]["max_num_batched_tokens"] = [16384, floor - 1, floor, 40960]
    case["max_trials"] = 1
    case["hypic_replay"] = dict(
        schema="switch-hypic-replay/v1",
        implementation_sha256=digest("offline replay budget example"),
        workloads=[
            dict(
                workload_sha256=digest(work),
                shared_prefix_tokens=w["shared_prefix_tokens"],
                seam_sink_tokens=w["seam_sink_tokens"],
            )
        ],
    )
    if mixed:
        import switch_hypic_mix as mix

        contract = case["hypic_replay"]
        contract.update(schema=mix.SCHEMA, implementation_sha256=digest("offline mixed example"))
        # A deliberately constructed schedule. No path is inferred from historical totals.
        contract["workloads"][0]["routes"] = [
            dict(
                id=i,
                path="build" if i == 0 else "replay" if i < 3 else "bypass",
                prefix_sha256=digest("offline shared prefix") if i < 3 else None,
            )
            for i in range(n)
        ]
    return case


def compare(history):
    """Same one-trial cap. Never feed an archived gain or clock to the selector."""
    import switch_joint as joint
    import switch_space

    case = example_case(history)
    profile = joint.trace(joint.EXAMPLES / "communication", 4, case["baseline"])
    out = dict(
        synthetic=True, measured=False, max_trials=case["max_trials"], device_requested=False
    )
    for label in ("hypic", "ordinary"):
        if label == "ordinary":
            case.pop("hypic_replay")
        space = switch_space.enumerate_space(case)
        policy = joint.defaults(case, profile)
        decision = joint.rank.plan(case, space, profile, policy)["decision"]
        selected = decision.get("request", {}).get("treatment", {})
        out[label] = dict(
            action=decision["action"],
            budget=selected.get("max_num_batched_tokens"),
            evaluated=space["evaluated"],
            prefilter=space.get("hypic_replay"),
        )
    return out


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--example-case", action="store_true", help="emit only the synthetic joint plan input"
    )
    mode.add_argument(
        "--mixed-case",
        action="store_true",
        help="emit a synthetic build, reuse and bypass plan input",
    )
    mode.add_argument(
        "--compare", action="store_true", help="compare one-trial selection with ordinary chunking"
    )
    args = parser.parse_args(argv)
    try:
        history = audit()
        result = (
            example_case(history, mixed=args.mixed_case)
            if args.example_case or args.mixed_case
            else compare(history)
            if args.compare
            else history
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
