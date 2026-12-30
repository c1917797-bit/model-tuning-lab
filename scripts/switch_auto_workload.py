"""Local CPU callback timing over the unmodified fixed-batch input.

The synchronous callback owns tokenization and generation. Its wall time is
observable, but per-request completion times, engine co-scheduling, internal
truncation and device placement are not established by this interface.
"""

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

import switch_pair_risk as risk
import switch_auto_live as live
import switch_rewrite_dataset as dataset
from switch_rewrite_metrics import _distribution
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


ARMS = ("old_native", "new_native", "new_optimized")
REPEATS = 3
METRICS = ("requests_per_s", "tokens_per_s", "mean_ttft_ms", "ttft_p95_ms", "batch_wall_p95_ms")


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _capture(generate, batch, limit):
    original = batch.copy()
    start = time.perf_counter_ns()
    reply = generate(batch, limit)
    elapsed = time.perf_counter_ns() - start
    require(
        elapsed > 0 and batch == original and type(reply) is list and len(reply) == len(original),
        "changed fixed batch, incomplete callback or nonpositive duration",
    )
    rows = []
    for r in reply:
        require(
            type(r) is dict
            and r.keys() == {"text", "token_count", "stop", "first_ns"}
            and type(r["text"]) is str,
            "expected one CPU generation per input",
        )
        rows.append(
            dict(
                first_ns=r["first_ns"],
                token_count=r["token_count"],
                stop=r["stop"],
                empty=not r["text"].strip(),
                answer_sha256=_sha(r["text"]),
            )
        )
    group = dict(wall_ns=elapsed, rows=rows)
    _check(group, len(batch), limit)
    return group


def _check(group, width, limit, *, keys=None, events=None, requests=None):
    require(
        type(group) is dict
        and group.keys() in ({"wall_ns", "rows"}, {"wall_ns", "rows", "events"})
        and (events is None or ("events" in group) is events)
        and type(group["wall_ns"]) is int
        and 0 < group["wall_ns"] < 2**63
        and type(group["rows"]) is list
        and len(group["rows"]) == width,
        "invalid CPU batch timing or size",
    )
    for r in group["rows"]:
        require(
            type(r) is dict
            and r.keys() == {"first_ns", "token_count", "stop", "empty", "answer_sha256"}
            and type(r["first_ns"]) is int
            and 0 < r["first_ns"] <= group["wall_ns"]
            and type(r["token_count"]) is int
            and 0 <= r["token_count"] <= limit
            and type(r["stop"]) is bool
            and type(r["empty"]) is bool
            and (r["token_count"] or r["empty"])
            and bound_sha(r["answer_sha256"])
            and (r["answer_sha256"] != _sha("") or r["empty"]),
            "invalid first token, output count or stop flag",
        )
    if "events" in group:
        live.check(group, keys, requests=requests)


def _stats(groups):
    spans = [g["wall_ns"] for g in groups]
    rows = [r for g in groups for r in g["rows"]]
    count, elapsed = sum(r["token_count"] for r in rows), sum(spans)
    first = [r["first_ns"] for r in rows if r["token_count"]]
    return dict(
        requests=len(rows),
        groups=len(groups),
        measured_ns=elapsed,
        output_tokens=count,
        requests_per_s=len(rows) * 1e9 / elapsed,
        tokens_per_s=count * 1e9 / elapsed,
        mean_ttft_ms=sum(first) / (len(first) * 1e6) if first else None,
        ttft_p95_ms=_distribution(first)["p95"] / 1e6 if first else None,
        batch_wall_p95_ms=_distribution(spans)["p95"] / 1e6,
        first_token_count=len(first),
    )


def _outputs(rows, keys, prompts, seen, limit):
    signatures, drift = [], 0
    for r, k in zip(rows, keys):
        sig = (r["answer_sha256"], r["token_count"], r["stop"], r["empty"])
        drift += seen.setdefault(prompts[k], sig) != sig
        signatures.append(sig)
    return dict(
        answers_sha256=digest(signatures),
        empty=sum(r["empty"] for r in rows),
        truncated=sum(not r["stop"] and r["token_count"] == limit for r in rows),
        at_limit=sum(r["token_count"] == limit for r in rows),
        not_stopped=sum(not r["stop"] for r in rows),
        output_drift=drift,
    )


def _batch(main, tail, rounds, prompts, seen, limit):
    width = main["batch"]
    keys = [k for g in main["groups"] + tail["groups"] for k in g]
    require(type(rounds) is list and len(rounds) == REPEATS + 1, "missing CPU warmup or repeat")
    runs, measured, reasons = [], [], set()
    for i, groups in enumerate(rounds):
        require(type(groups) is list and len(groups) * width == len(keys), "incomplete CPU round")
        for j, g in enumerate(groups):
            _check(g, width, limit, keys=keys[j * width : (j + 1) * width])
        primary = groups[: len(main["groups"])]
        if i:
            measured.extend(primary)
        rows = [r for g in groups for r in g["rows"]]
        split = dataset.COMMON
        outcomes = {}
        for name, a, b in (
            ("primary", 0, split),
            ("tail", split, dataset.ROWS),
            ("padding", dataset.ROWS, len(rows)),
        ):
            part = _outputs(rows[a:b], keys[a:b], prompts, seen, limit)
            outcomes[name] = part
            for key, value in part.items():
                if key != "answers_sha256" and value:
                    reasons.add(("warmup." if not i else "") + name + "." + key)
        runs.append(
            dict(
                **_stats(primary),
                outcomes=outcomes,
                coverage_ns=sum(g["wall_ns"] for g in groups[len(primary) :]),
                answers_sha256=digest([r["answers_sha256"] for r in outcomes.values()]),
            )
        )
    medians, variance, unstable = {}, {}, []
    for key in METRICS:
        xs = [r[key] for r in runs[1:]]
        medians[key] = statistics.median(xs) if None not in xs else None
        variance[key] = statistics.variance(xs) if None not in xs else None
        if None in xs or min(xs) <= 0 or max(xs) / min(xs) > 1.10:
            unstable.append(key)
    return dict(
        batch=width,
        padding=tail["padding"],
        main_rows=dataset.COMMON,
        tail_rows=dataset.ROWS - dataset.COMMON,
        warmup=runs[0],
        runs=runs[1:],
        pooled=_stats(measured),
        median=medians,
        variance=variance,
        unstable=unstable,
        reasons=sorted(reasons),
        answers_sha256=digest([r["answers_sha256"] for r in runs]),
    )


def _report(arm, workload, limit, measurements):
    require(
        arm in ARMS
        and type(limit) is int
        and 1 <= limit <= 2**31 - 1
        and type(measurements) is list
        and len(measurements) == len(dataset.WIDTHS),
        "invalid CPU arm, token cap or width count",
    )
    seen = {}
    batches = [
        _batch(main, tail, rounds, workload["prompts"], seen, limit)
        for main, tail, rounds in zip(workload["batches"], workload["coverage"], measurements)
    ]
    reasons = [f"batch{b['batch']}.{why}" for b in batches for why in b["reasons"]]
    modes = {"events" in g for batch in measurements for run in batch for g in run}
    require(len(modes) == 1, "mixed live and synchronous CPU measurements")
    data = dict(
        arm=arm,
        scope="cpu_diagnostic",
        schema="switch-auto-workload/v1",
        workload_sha256=digest(workload),
        dataset_sha256=dataset.SHA256,
        script_sha256=script_id("switch_auto_workload.py"),
        rows=dataset.ROWS,
        warmups=1,
        repeats=REPEATS,
        max_tokens=limit,
        measurements=measurements,
        batches=batches,
        reasons=reasons,
        passed=not reasons,
        quality_evidence=False,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
        performance_evidence=False,
        old_best=False,
        rank_steps_checked=False,
    )
    if True in modes:
        data["timing"] = "live_token_ids"
    return dict(data, record_sha256=digest(data))


def acquire(arm, generate, *, max_tokens=512):
    """Time one warmup and three complete passes per width. No prompt shortening."""
    require(
        arm in ARMS
        and callable(generate)
        and type(max_tokens) is int
        and 1 <= max_tokens <= 2**31 - 1,
        "need a CPU arm, callback and positive output limit",
    )
    prompts = dataset.corpus()
    workload = dataset._workload(prompts)
    measurements = []
    for main, tail in zip(workload["batches"], workload["coverage"]):
        groups = main["groups"] + tail["groups"]
        measurements.append(
            [
                [_capture(generate, [prompts[k] for k in keys], max_tokens) for keys in groups]
                for _ in range(REPEATS + 1)
            ]
        )
    return _report(arm, workload, max_tokens, measurements)


def _publish(folder, index, body):
    """Atomic no-clobber publication. Windows rename rejects an existing target."""
    pin = digest(body)
    tmp = tempfile.NamedTemporaryFile(dir=folder, prefix=".pending-", delete=False)
    path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(json.dumps(dict(body, sha256=pin), allow_nan=False).encode())
            tmp.flush()
            os.fsync(tmp.fileno())
        target = folder / f"{index:08}.json"
        if os.name == "nt":
            os.rename(path, target)
        else:
            os.link(path, target)
    finally:
        path.unlink(missing_ok=True)
    return pin


def _read(path):
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= 65536,
        "invalid CPU progress file",
    )
    obj = json.loads(path.read_bytes(), object_pairs_hook=dataset._unique)
    require(type(obj) is dict, "invalid CPU progress object")
    pin = obj.pop("sha256", None)
    require(pin == digest(obj), "changed CPU progress")
    return obj, pin


def _position(index, pin, width, count, workload):
    i = dataset.WIDTHS.index(width)
    main = workload["batches"][i]["groups"]
    groups = main + workload["coverage"][i]["groups"]
    turn, group = divmod(count, len(groups))
    require(turn <= REPEATS, "excess CPU groups")
    keys = groups[group]
    return dict(
        index=index,
        previous_sha256=pin,
        batch=width,
        round=turn,
        group=group,
        section="primary" if group < len(main) else "coverage",
        keys_sha256=digest(keys),
    ), keys


_ERRORS = ("MemoryError", "RuntimeError", "ValueError", "TimeoutError", "CallbackError")


def _attempt(position, error, measurement):
    rows = measurement["rows"] if measurement else []
    return dict(
        **position,
        error_type=error,
        wall_ns=measurement["wall_ns"] if measurement else None,
        first_ns=[r["first_ns"] for r in rows],
        token_counts=[r["token_count"] for r in rows],
        output_tokens=sum(r["token_count"] for r in rows) if measurement else None,
        stopped=sum(r["stop"] for r in rows) if measurement else None,
    )


def resume(
    arm,
    generate,
    folder,
    *,
    binding_sha256,
    max_tokens=512,
    max_calls=None,
    widths=None,
    expected_sha256=None,
    event_timeout_s=None,
    requests=None,
    observe=None,
):
    """Resume one arm in a private local directory. Budget counts attempts, including failures.

    The caller pins the runner, checkpoint, tokenizer and settings in binding_sha256.
    Pin the previous progress_sha256 externally to detect rollback or wholesale replacement.
    With max_calls=0 only inspect an existing journal. No result is service evidence.
    """
    allowed = dataset.WIDTHS if widths is None else widths
    timed = event_timeout_s is not None
    require(
        arm in ARMS
        and type(max_tokens) is int
        and 0 < max_tokens < 2**31
        and (max_calls is None or (type(max_calls) is int and max_calls >= 0))
        and (max_calls == 0 or callable(generate))
        and (observe is None or (timed and callable(observe)))
        and (
            not timed
            or (
                type(event_timeout_s) is int
                and event_timeout_s > 0
                and (max_calls == 0 or type(requests) is dict)
            )
        )
        and bound_sha(binding_sha256)
        and (expected_sha256 is None or bound_sha(expected_sha256))
        and type(allowed) in (tuple, list)
        and allowed
        and all(type(w) is int and w in dataset.WIDTHS for w in allowed)
        and len(allowed) == len(set(allowed)),
        "invalid CPU progress parameters",
    )
    allowed = set(allowed)
    prompts = dataset.corpus()
    workload = dataset._workload(prompts)
    header = dict(
        schema="switch-cpu-progress/v1",
        arm=arm,
        binding_sha256=binding_sha256,
        max_tokens=max_tokens,
        dataset_sha256=dataset.SHA256,
        workload_sha256=digest(workload),
        script_sha256=script_id("switch_auto_workload.py"),
        repeats=REPEATS,
        warmups=1,
    )
    if timed:
        header["event_timeout_s"] = event_timeout_s
    folder = Path(folder)
    require(
        not str(folder).startswith(("//", "\\\\")) and not folder.is_symlink(),
        "expected private local CPU progress folder",
    )
    if max_calls != 0 and expected_sha256 is None:
        folder.mkdir(parents=True, exist_ok=True)
    require(folder.is_dir(), "missing CPU progress folder")
    entries = sorted(p for p in folder.iterdir() if not p.name.startswith(".pending-"))
    require(
        all(p.name == f"{i:08}.json" for i, p in enumerate(entries)),
        "missing or unexpected CPU progress entry",
    )
    if entries:
        _, pin = _read(entries[0])
        require(pin == digest(header), "CPU binding, script or workload changed")
    else:
        require(max_calls != 0 and expected_sha256 is None, "missing CPU progress header")
        pin = _publish(folder, 0, header)

    groups = {w: [] for w in dataset.WIDTHS}
    errors = dict.fromkeys(groups)
    totals = {w: ((dataset.ROWS + w - 1) // w) * (1 + REPEATS) for w in groups}
    cursor = 0
    halted = False
    for index, path in enumerate(entries[1:], 1):
        body, next_pin = _read(path)
        w = body.get("batch")
        require(type(w) is int and w in groups, "invalid CPU progress batch")
        position, keys = _position(index, pin, w, len(groups[w]), workload)
        error, measurement = body.pop("error_type", False), body.pop("measurement", False)
        require(digest(body) == digest(position), "CPU batch prefix, round or slot mismatch")
        if error is None:
            _check(measurement, w, max_tokens, keys=keys, events=timed, requests=requests)
            groups[w].append(measurement)
            if observe and observe(w, len(groups[w]) - 1, measurement):
                halted = True
        else:
            require(error in _ERRORS and measurement is None, "invalid CPU failure")
        errors[w] = error
        cursor = dataset.WIDTHS.index(w) + 1
        pin = next_pin
    require(expected_sha256 is None or pin == expected_sha256, "CPU progress pin mismatch")

    attempts = []
    while not halted and (max_calls is None or len(attempts) < max_calls):
        order = dataset.WIDTHS[cursor:] + dataset.WIDTHS[:cursor]
        w = next((w for w in order if w in allowed and len(groups[w]) < totals[w]), None)
        if w is None:
            break
        index = max(len(entries), 1) + len(attempts)
        position, keys = _position(index, pin, w, len(groups[w]), workload)
        try:
            texts = [prompts[k] for k in keys]
            if timed:
                measurement = generate(texts, keys, workload["prompts"], max_tokens)
                _check(measurement, w, max_tokens, keys=keys, events=True, requests=requests)
            else:
                measurement = _capture(generate, texts, max_tokens)
        except Exception as exc:
            # Never persist arbitrary exception text or an untrusted class name.
            name = type(exc).__name__
            errors[w] = name if name in _ERRORS else "CallbackError"
            measurement = None
            allowed.remove(w)
        else:
            errors[w] = None
            groups[w].append(measurement)
        body = dict(position, error_type=errors[w], measurement=measurement)
        pin = _publish(folder, index, body)
        attempts.append(_attempt(position, errors[w], measurement))
        if measurement and observe and observe(w, len(groups[w]) - 1, measurement):
            halted = True
        cursor = dataset.WIDTHS.index(w) + 1

    batches, measurements = [], []
    for w, done in groups.items():
        count = totals[w] // (1 + REPEATS)
        measurements.append([done[i : i + count] for i in range(0, len(done), count)])
        batches.append(
            dict(
                batch=w,
                completed_groups=len(done),
                total_groups=totals[w],
                complete=len(done) == totals[w],
                error_type=errors[w],
            )
        )
    complete = all(b["complete"] for b in batches)
    return dict(
        arm=arm,
        scope="cpu_diagnostic",
        status="complete" if complete else ("blocked" if any(errors.values()) else "partial"),
        calls=len(attempts),
        attempts=attempts,
        batches=batches,
        progress_sha256=pin,
        record=_report(arm, workload, max_tokens, measurements) if complete else None,
        service_evidence=False,
        performance_evidence=False,
        deployment_permitted=False,
    )


def _pair(left, right, *, same_model):
    def samples(arm, work):
        return [(r[work], r["measured_ns"]) for r in arm["runs"]]

    rate, pooled = risk.compare(samples(left, "requests"), samples(right, "requests"))
    medians = [
        statistics.median(Fraction(n, t) for n, t in samples(a, "requests")) for a in (left, right)
    ]
    reasons = []
    if medians[1] <= medians[0] or pooled <= 1:
        reasons.append("no_strict_request_gain")
    if left["unstable"] or right["unstable"]:
        reasons.append("unstable")
    for key in ("ttft_p95_ms", "batch_wall_p95_ms"):
        for view in ("median", "pooled"):
            a, b = left[view][key], right[view][key]
            if a is None or b is None or b > a:
                reasons.append(view + "." + key)
    token_rate = None
    if same_model and all(r["output_tokens"] for b in (left, right) for r in b["runs"]):
        token_rate, _ = risk.compare(
            samples(left, "output_tokens"), samples(right, "output_tokens")
        )
    return dict(
        batch=left["batch"],
        requests_per_s=rate,
        tokens_per_s=token_rate,
        reasons=reasons,
        same_answers=left["answers_sha256"] == right["answers_sha256"],
    )


def compare(arms):
    """Rebuild summaries and distinguish output consistency from diagnostic speed."""
    require(type(arms) is dict and arms.keys() == set(ARMS), "need three CPU diagnostics")
    workload = dataset._workload(dataset.corpus())
    batches, reasons = {}, []
    for arm in ARMS:
        raw = arms[arm]
        require(
            type(raw) is dict
            and raw.get("max_tokens") == arms[ARMS[0]].get("max_tokens")
            and raw.get("timing") == arms[ARMS[0]].get("timing"),
            "inconsistent token cap",
        )
        check = _report(arm, workload, raw.get("max_tokens"), raw.get("measurements"))
        require(digest(check) == digest(raw), "changed CPU report")
        batches[arm] = check["batches"]
        reasons.extend(arm + "." + r for r in check["reasons"])
    pairs = {}
    for i, left in enumerate(ARMS):
        for right in ARMS[i + 1 :]:
            pairs[left + "_to_" + right] = [
                _pair(a, b, same_model=left == "new_native")
                for a, b in zip(batches[left], batches[right])
            ]
    for row in pairs["new_native_to_new_optimized"]:
        if not row["same_answers"]:
            reasons.append(f"batch{row['batch']}.optimized_output_drift")
    return dict(
        scope="cpu_diagnostic",
        rows=dataset.ROWS,
        dataset_sha256=dataset.SHA256,
        max_tokens=arms[ARMS[0]]["max_tokens"],
        warmups=1,
        repeats=REPEATS,
        arms={
            name: [{k: v for k, v in b.items() if k not in ("warmup", "runs")} for b in rows]
            for name, rows in batches.items()
        },
        passed=not reasons,
        veto=bool(reasons),
        reasons=reasons,
        pairs=pairs,
        consistent_speedup=not reasons
        and all(
            not r["reasons"]
            for k, rows in pairs.items()
            if k.endswith("_to_new_optimized")
            for r in rows
        ),
        quality_evidence=False,
        service_evidence=False,
        device_requested=False,
        performance_evidence=False,
        old_best=False,
        deployment_permitted=False,
        rank_steps_checked=False,
    )
