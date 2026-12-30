"""Replay private query_rewrite fixed-batch offline timing receipts."""

import statistics
from collections import Counter
from fractions import Fraction

import switch_rewrite_execution as execution
import switch_pair_risk as risk
import switch_rewrite_feedback as feedback
import switch_rewrite_timing
from switch_rewrite_dataset import WIDTHS

from switch_trial import digest, require
from switch_tuning import bound_sha, require_fixed_clock

SCHEMA = "switch-rewrite-receipt/v1"
CONTROL, CANDIDATE, INCUMBENT = "new_native", "new_optimized", "old_best"
_CLOCK_LIMIT = 2**63 - 1
_EMPTY = digest([])
_RATES = ("tokens_per_s", "requests_per_s")
_LATENCIES = ("ttft_p95_ms", "tpot_p95_ms", "e2e_p95_ms")
_METRICS = _RATES + _LATENCIES


def _nat(x, minimum=1):
    return type(x) is int and minimum <= x <= _CLOCK_LIMIT


def _fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), "unexpected receipt fields")


def _array(items, length):
    require(type(items) is list and len(items) == length, "incomplete or excess batch data")


def _schedule(specs, primary=None):
    if primary is not None and specs == []:
        return []
    _array(specs, len(WIDTHS))
    expected = None
    for spec, width in zip(specs, WIDTHS):
        _fields(spec, "batch groups" if primary is None else "batch groups padding")
        require(_nat(spec["batch"]) and spec["batch"] == width, "fixed batch width or order")
        require(type(spec["groups"]) is list, "missing groups")
        flat = []
        for group in spec["groups"]:
            _array(group, width)
            require(all(map(bound_sha, group)), "invalid request binding")
            flat.extend(group)
        if primary is not None:
            pad = spec["padding"]
            require(_nat(pad, 0) and pad < width and pad <= len(flat), "invalid padding")
            count = len(flat) - pad
            require(flat[count:] == primary[:pad], "coverage must pad from primary prefix")
            flat = flat[:count]
        if expected is None:
            expected = flat
        require(flat == expected and len(set(flat)) == len(flat), "cohort or order drift")
    return expected


def check_benchmark_flag(label, value):
    """Instrumented passes have a separate collector, never a timing-plan override."""
    require(label not in ("arrival_steps", "arrival_tail"), "arrival evidence in fixed batch")
    if label in ("profiling", "instrumented", "msprof", "enable_profiling", "profiler"):
        require(value is False, "instrumentation in benchmark")
    if label in ("mode", "source", "protocol", "purpose", "measurement_purpose"):
        require(
            str(value).strip().casefold() not in ("profiling", "instrumented", "msprof", "profile"),
            "instrumentation in benchmark",
        )


def sample_id(arm_sha256, purpose, nonce):
    require(purpose in ("benchmark", "msprof") and bound_sha(nonce), "invalid sample binding")
    return digest(["switch-rewrite-sample/v1", arm_sha256, purpose, nonce])


def _check_config(item, scope):
    if type(item) is list:
        for value in item:
            _check_config(value, scope)
    if type(item) is dict:
        require_fixed_clock(item)
        for key, value in item.items():
            label = str(key).strip().casefold()
            check_benchmark_flag(label, value)
            if label == "arrival_mode":
                require(value == "fixed_batch", "fixed batch only")
            if label in ("apply_chat_template", "add_special_tokens", "prefix_cache", "ignore_eos"):
                require(value is False, "rewrite protocol drift")
            if scope == "offline_engine":
                if label in ("synthetic", "synthetic_trace", "demo", "fixture", "simulated"):
                    require(value is False, "non-engine provenance")
                if label == "scope":
                    require(value == scope, "mixed scope")
                if label in ("mode", "source", "protocol") and type(value) is str:
                    require(
                        value.strip().casefold()
                        not in ("fixture", "simulated", "demo", "synthetic", "cpu_diagnostic"),
                        "non-engine provenance",
                    )
            _check_config(value, scope)


def check_plan(plan, section="batches"):
    """Preflight the fixed schedule before activating a caller-owned engine."""
    require(
        type(plan) is dict
        and section in ("batches", "coverage")
        and plan.get("workload") == "query_rewrite"
        and plan.get("scope") in ("fixture", "offline_engine", "cpu_diagnostic")
        and _nat(plan.get("max_tokens"))
        and plan["max_tokens"] <= 2**31 - 1
        and _nat(plan.get("repeats"), 3)
        and plan["repeats"] <= 10
        and _nat(plan.get("warmups"))
        and plan["warmups"] <= 10
        and type(plan.get("temperature", 0)) in (int, float)
        and plan.get("temperature", 0) == 0
        and type(plan.get("seed", 0)) is int
        and plan.get("seed", 0) == 0
        and type(plan.get("prompts")) is dict
        and type(plan.get("arms")) is dict
        and plan["arms"].keys() == {CONTROL, CANDIDATE, INCUMBENT},
        "invalid query_rewrite fixed batch plan",
    )
    # The separately replayed preflight contains planner axes (0/1) rather
    # than generation settings (JSON booleans).
    _check_config({k: v for k, v in plan.items() if k != "preflight"}, plan["scope"])
    primary = _schedule(plan.get("batches"))
    require(primary and len(primary) % 80 == 0, "primary must contain complete cohorts")
    coverage = _schedule(plan.get("coverage"), primary)
    require(
        set(primary).isdisjoint(coverage)
        and set(primary + coverage) == plan["prompts"].keys()
        and all(map(bound_sha, plan["prompts"].values()))
        and (coverage or section != "coverage"),
        "prompt coverage mismatch or no supplemental rows",
    )
    arms = plan["arms"]
    for arm in arms.values():
        require(type(arm) is dict and _nat(arm.get("devices")), "device count required")
        pins = [arm.get(k + "_sha256") for k in ("model", "tokenizer", "runtime", "hardware")]
        require(all(map(bound_sha, pins)) and len(set(pins)) == 4, "missing arm identities")
    execution.required(plan)
    for arm in arms.values():
        require(
            all(arm[k] == arms[CONTROL][k] for k in ("hardware_sha256", "devices")),
            "hardware or device count drift",
        )
    require(
        all(arms[CONTROL][k] == arms[CANDIDATE][k] for k in ("model_sha256", "tokenizer_sha256"))
        and arms[CONTROL]["runtime_sha256"] != arms[CANDIDATE]["runtime_sha256"]
        and arms[CONTROL]["model_sha256"] != arms[INCUMBENT]["model_sha256"],
        "unpaired or indistinguishable arms",
    )
    return plan[section]


def _prepare(plan, control, section, prior):
    check_plan(plan, section)
    if "preflight" in plan or plan["scope"] == "offline_engine":
        from switch_rewrite_preflight import check

        check(plan, execution=True)
    state = dict(end=0, inputs={}, outputs={}, seen={digest(plan)})
    for arm in plan["arms"].values():
        state["seen"].add(digest(arm))
        state["seen"].update(v for k, v in arm.items() if k.endswith("_sha256") and bound_sha(v))
    if control == CONTROL:
        require(prior is None, "unexpected prior")
    else:
        require(
            control == INCUMBENT and type(prior) is dict,
            "old_best requires paired primary prior",
        )
        gate = _stage(plan, prior, CONTROL, "batches", state, None)
        require(gate["front_gate"], "front gate not met")
    return state


def check_stage(plan, control, *, section="batches", prior=None):
    """Repeat the front gate before allowing old_best to start."""
    _prepare(plan, control, section, prior)
    return plan[section]


def _request(plan, row, key, name, start, state):
    _fields(
        row,
        "request_sha256 prompt_sha256 input_tokens answer_sha256 tokens "
        "first_ns last_ns end_ns finish empty"
        + (" input_ids_sha256" if "preflight" in plan else "")
        + (" visible_ns" if execution.required(plan) else ""),
    )
    require(
        row["request_sha256"] == key
        and row["prompt_sha256"] == plan["prompts"][key]
        and _nat(row["input_tokens"]),
        "request order or input mismatch",
    )
    binding = (row["prompt_sha256"], plan["arms"][name]["tokenizer_sha256"])
    size = row["input_tokens"]
    if "preflight" in plan:
        side = "old" if name == INCUMBENT else "new"
        ref = plan["preflight"]["tokens"][side]["requests"][key]
        require(
            size == ref["input_tokens"] and row["input_ids_sha256"] == ref["input_ids_sha256"],
            "effective input tokens differ from preflight",
        )
    require(state["inputs"].setdefault(binding, size) == size, "input token count drift")
    count, finish, answer = row["tokens"], row["finish"], row["answer_sha256"]
    first, last, end = row["first_ns"], row["last_ns"], row["end_ns"]
    require(
        _nat(count, 0)
        and count <= plan["max_tokens"]
        and type(row["empty"]) is bool
        and bound_sha(answer)
        and _nat(end)
        and start < end,
        "invalid output or timing",
    )
    if count:
        require(
            finish in ("stop", "length", "error")
            and answer != _EMPTY
            and _nat(first)
            and _nat(last)
            and start < first <= last <= end
            and (first == last) == (count == 1),
            "invalid generated token clock",
        )
    else:
        require(
            finish in ("error", "prefill")
            and row["empty"]
            and answer == _EMPTY
            and first is None
            and last is None,
            "invalid empty generation",
        )
    # A missing answer key cannot establish accuracy. This tests deterministic
    # equivalence only within the new model and repeatability within the old.
    family = (row["prompt_sha256"], name == INCUMBENT)
    signature = (answer, count, finish, row["empty"])
    return state["outputs"].setdefault(family, signature) == signature


def _distribution(values):
    ordered = sorted(values)
    if not values:
        return dict(n=0, p50=None, p95=None, p99=None, max=None)
    ranks = {f"p{p}": ordered[(len(ordered) * p - 1) // 100] for p in (50, 95, 99)}
    return dict(n=len(ordered), max=ordered[-1], **ranks)


def _run_arm(plan, schedule, arm, name, state, *, purpose="benchmark", latency=None):
    traced = execution.required(plan)
    _fields(
        arm,
        "name arm_sha256 sample_sha256 activation_sha256 quiescent released peak_bytes groups"
        + (" settings_sha256" if "preflight" in plan else "")
        + (" measurement_purpose sample_nonce" if traced else ""),
    )
    if traced:
        require(
            arm["measurement_purpose"] == purpose
            and arm["sample_sha256"] == sample_id(arm["arm_sha256"], purpose, arm["sample_nonce"]),
            "different measurement purpose or sample",
        )
    else:
        require(purpose == "benchmark", "profiling requires worker steps")
    if "preflight" in plan:
        require(
            arm["settings_sha256"] == plan["preflight"]["settings_sha256"][name],
            "different effective settings",
        )
    spec = plan["arms"][name]
    require(
        arm["name"] == name
        and arm["arm_sha256"] == digest(spec)
        and arm["quiescent"] is True
        and arm["released"] is True,
        "arm order, pin or release",
    )
    for field in ("sample_sha256", "activation_sha256") + (("sample_nonce",) if traced else ()):
        pin = arm[field]
        require(
            bound_sha(pin) and pin not in state["seen"], "missing or reused sample or activation"
        )
        state["seen"].add(pin)
    peak = arm["peak_bytes"]
    if plan["scope"] == "cpu_diagnostic":
        require(peak is None, "CPU diagnostic cannot report device peaks")
    else:
        _array(peak, spec["devices"])
        require(all(map(_nat, peak)), "per-device peaks required")
    _array(arm["groups"], len(schedule["groups"]))
    ttft, tpot, e2e, inputs, outputs, durations = [], [], [], [], [], []
    finishes = Counter()
    empty = mismatches = 0
    timing = []
    for index, (group, keys) in enumerate(zip(arm["groups"], schedule["groups"])):
        _fields(group, "start_ns requests execution" if traced else "start_ns requests")
        start = group["start_ns"]
        require(_nat(start, 0) and start >= state["end"], "overlap or clock reset")
        _array(group["requests"], len(keys))
        for key, row in zip(keys, group["requests"]):
            if not _request(plan, row, key, name, start, state):
                mismatches += 1
            first, count = row["first_ns"], row["tokens"]
            if count:
                ttft.append((first - start) / 1e6)
            if count > 1:
                tpot.append((row["last_ns"] - first) / ((count - 1) * 1e6))
            e2e.append((row["end_ns"] - start) / 1e6)
            if latency is not None:
                # Preserve the integer clock and exact per-output denominator
                # until after order selection and comparison. Never retain IDs.
                if count:
                    latency["ttft_p95_ms"].append(first - start)
                if count > 1:
                    latency["tpot_p95_ms"].append(Fraction(row["last_ns"] - first, count - 1))
                latency["e2e_p95_ms"].append(row["end_ns"] - start)
            inputs.append(row["input_tokens"])
            outputs.append(count)
            finishes[row["finish"]] += 1
            empty += int(row["empty"])
            state["end"] = max(state["end"], row["end_ns"])
        if traced:
            mapping = execution.check_group(
                plan, name, group, arm["sample_sha256"], arm["activation_sha256"], index
            )
            require(
                state.setdefault("topology", {}).setdefault(name, mapping) == mapping,
                "rank mapping drift",
            )
            timing.append(switch_rewrite_timing.analyze(group))
        durations.append(state["end"] - start)
    # Each group's slowest completion includes teardown indicated by end_ns.
    # Only the measured group intervals count, no model loading or digest work.
    elapsed = sum(durations)
    return dict(
        requests=len(outputs),
        groups=len(durations),
        measured_ns=elapsed,
        **({"execution_timing": switch_rewrite_timing.aggregate(timing)} if traced else {}),
        group_ms=_distribution([d / 1e6 for d in durations]),
        input_tokens=_distribution(inputs),
        output_tokens=_distribution(outputs),
        total_input_tokens=sum(inputs),
        total_output_tokens=sum(outputs),
        requests_per_s=len(outputs) * 1e9 / elapsed,
        tokens_per_s=sum(outputs) * 1e9 / elapsed,
        ttft_ms=_distribution(ttft),
        tpot_ms=_distribution(tpot),
        e2e_ms=_distribution(e2e),
        single_token=outputs.count(1),
        at_limit=outputs.count(plan["max_tokens"]),
        empty=empty,
        output_mismatches=mismatches,
        finish_counts={k: finishes[k] for k in ("stop", "length", "prefill", "error")},
        peak_bytes=list(peak) if peak is not None else None,
    )


def _aggregate(rounds, warmups):
    measured = rounds[warmups:]
    values = {k: [r[k] for r in measured] for k in _RATES}
    for k in ("ttft", "tpot", "e2e"):
        values[k + "_p95_ms"] = [r[k + "_ms"]["p95"] for r in measured]
    medians, ratios = {}, {}
    for k, xs in values.items():
        medians[k] = statistics.median(xs) if None not in xs else None
        ratios[k] = max(xs) / min(xs) if None not in xs and min(xs) > 0 else None
    peaks = None
    if measured[0]["peak_bytes"] is not None:
        peaks = [max(card) for card in zip(*(r["peak_bytes"] for r in measured))]
    return dict(
        runs=measured,
        warmups=rounds[:warmups],
        median=medians,
        max_over_min=ratios,
        peak_bytes=peaks,
        output_consistent=all(not r["output_mismatches"] for r in rounds),
        all_nonempty_stops=all(
            not r["empty"] and not r["at_limit"] and r["finish_counts"]["stop"] == r["requests"]
            for r in rounds
        ),
        at_limit=sum(r["at_limit"] for r in rounds),
    )


def _latency_panel(control, treatment, same):
    """Pool the measured requests of one fixed width, never the P95s of rounds."""
    result = {}
    for key in _LATENCIES:
        left, right = control[key], treatment[key]
        if not left or not right or (key == "tpot_p95_ms" and not same):
            result[key] = None
            continue
        x, y = (_distribution(values)["p95"] for values in (left, right))
        result[key] = dict(
            control=float(x / 1_000_000),
            treatment=float(y / 1_000_000),
            control_count=len(left),
            treatment_count=len(right),
            pooled_ratio=float(y / x),
            latency_margin=float((x - y) / x),
            relative_pass=y <= x,
        )
    return result


def _batch(plan, batch, schedule, control, state):
    _fields(batch, "batch rounds")
    require(_nat(batch["batch"]) and batch["batch"] == schedule["batch"], "batch mismatch")
    _array(batch["rounds"], plan["warmups"] + plan["repeats"])
    names = (control, CANDIDATE)
    by_name = {k: [] for k in names}
    latency = {k: {key: [] for key in _LATENCIES} for k in names}
    for i, pair in enumerate(batch["rounds"]):
        _array(pair, 2)
        for name, arm in zip(names if i % 2 == 0 else names[::-1], pair):
            samples = latency[name] if i >= plan["warmups"] and "padding" not in schedule else None
            by_name[name].append(_run_arm(plan, schedule, arm, name, state, latency=samples))
    arms = {k: _aggregate(v, plan["warmups"]) for k, v in by_name.items()}
    if control == INCUMBENT:
        require(arms[CANDIDATE]["output_consistent"], "candidate changed after front gate")
    same = plan["arms"][control]["tokenizer_sha256"] == plan["arms"][CANDIDATE]["tokenizer_sha256"]
    ratios = {}
    reasons = []
    for name, arm in arms.items():
        if not arm["output_consistent"]:
            reasons.append(name + ".output_drift")
        if not arm["all_nonempty_stops"]:
            reasons.append(name + ".empty_or_nonstop")
        if arm["at_limit"]:
            reasons.append(name + ".at_limit")
        for key, ratio in arm["max_over_min"].items():
            if ratio is None:
                reasons.append(name + ".unavailable." + key)
            elif ratio > 1.10:
                reasons.append(name + ".unstable." + key)
    for key in _METRICS:
        x, y = (arms[k]["median"][key] for k in names)
        comparable = "padding" not in schedule and (
            same or key in ("requests_per_s", "ttft_p95_ms", "e2e_p95_ms")
        )
        ratios[key] = y / x if comparable and x and y is not None else None
        # Both primary pairs need per-width regressions. Only new_native can
        # open the front gate. Tail and incomparable metrics have no ratio.
        if ratios[key] is not None and (y < x if key in _RATES else y > x):
            reasons.append("regression." + key)
    pooled = None
    pooled_latency = None
    if "padding" not in schedule:
        pooled = risk.rewrite(arms, control, CANDIDATE, same)
        pooled_latency = _latency_panel(latency[control], latency[CANDIDATE], same)
        for key, panel in {**pooled, **pooled_latency}.items():
            if panel and not panel["relative_pass"] and "regression." + key not in reasons:
                reasons.append("pooled_regression." + key)
    evidence = {}
    if execution.required(plan):
        evidence["phase_comparison"] = feedback.compare(
            arms[control],
            arms[CANDIDATE],
            primary="padding" not in schedule,
            matched_outputs=control == CONTROL
            and all(v["output_consistent"] and v["all_nonempty_stops"] for v in arms.values()),
        )
    return dict(
        **evidence,
        batch=batch["batch"],
        padding=schedule.get("padding", 0),
        arms=arms,
        same_tokenizer=same,
        pooled=pooled,
        pooled_latency=pooled_latency,
        candidate_over_control=ratios,
        reasons=reasons,
        output_consistent=all(x["output_consistent"] for x in arms.values()),
    )


def _stage(plan, receipt, control, section, state, prior_pin):
    _fields(receipt, "schema plan_sha256 scope section control candidate prior_sha256 batches")
    require(
        receipt["schema"] == SCHEMA
        and receipt["plan_sha256"] == digest(plan)
        and receipt["scope"] == plan["scope"]
        and receipt["section"] == section
        and receipt["control"] == control
        and receipt["candidate"] == CANDIDATE
        and receipt["prior_sha256"] == prior_pin,
        "receipt binding mismatch",
    )
    _array(receipt["batches"], len(WIDTHS))
    batches = [
        _batch(plan, batch, schedule, control, state)
        for batch, schedule in zip(receipt["batches"], plan[section])
    ]
    primary = section == "batches"
    gate = (
        primary
        and control == CONTROL
        and plan["scope"] != "cpu_diagnostic"
        and all(not b["reasons"] for b in batches)
    )
    return dict(
        schema="switch-rewrite-metrics/v1",
        scope=plan["scope"],
        section=section,
        plan_sha256=receipt["plan_sha256"],
        receipt_sha256=digest(receipt),
        control=control,
        candidate=CANDIDATE,
        prior_sha256=prior_pin,
        batches=batches,
        front_gate=gate,
        rank_steps_checked=execution.required(plan),
        diagnostic_only=not primary or plan["scope"] != "offline_engine",
        output_consistent=all(b["output_consistent"] for b in batches),
        all_nonempty_stops=all(
            arm["all_nonempty_stops"] for b in batches for arm in b["arms"].values()
        ),
        service_evidence=False,
        quality_evidence=False,
        deployment_permitted=False,
    )


def verify(plan, receipt, *, prior=None, section="batches"):
    """Recompute all metrics and recheck any prior before comparing the incumbent."""
    require(type(receipt) is dict, "paired receipt required")
    control = receipt.get("control")
    state = _prepare(plan, control, section, prior)
    return _stage(plan, receipt, control, section, state, None if prior is None else digest(prior))


def verify_coverage(plan, main, coverage, *, prior=None, prior_coverage=None):
    """Replay each primary stage and its tail in execution order on one clock."""
    require(type(main) is dict, "paired primary receipt required")
    control = main.get("control")
    state = _prepare(plan, control, "batches", prior)
    check_plan(plan, "coverage")
    front_tail = None
    if prior_coverage is not None:
        require(control == INCUMBENT, "unexpected front coverage")
        front_tail = _stage(plan, prior_coverage, CONTROL, "coverage", state, None)
    primary = _stage(
        plan, main, control, "batches", state, None if prior is None else digest(prior)
    )
    tail = _stage(plan, coverage, control, "coverage", state, primary["prior_sha256"])
    # The initial primary receipt, when supplied, has already passed every
    # criterion in _prepare. Keep unsuccessful supplemental evidence visible.
    checked = [x for x in (front_tail, primary, tail) if x is not None]
    return dict(
        tail,
        main_sha256=primary["receipt_sha256"],
        main_prior_sha256=primary["prior_sha256"],
        prior_coverage_sha256=None if front_tail is None else front_tail["receipt_sha256"],
        full_chain=front_tail is not None,
        paired_coverage=True,
        covered_requests=len(plan["prompts"]),
        combined_output_consistent=all(x["output_consistent"] for x in checked),
        combined_all_nonempty_stops=all(x["all_nonempty_stops"] for x in checked),
    )
