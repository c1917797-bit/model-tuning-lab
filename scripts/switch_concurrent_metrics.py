"""Client-side streaming clocks. No model invocation, throughput extrapolation or fixed batches."""

from fractions import Fraction
from hashlib import sha256
from statistics import median

import switch_pair_risk as risk
import switch_rewrite_metrics as fixed
from switch_trial import digest, require
from switch_tuning import bound_sha


_PINS = ("request_sha256", "prompt_sha256", "input_ids_sha256", "answer_sha256", "stream_sha256")
_NUMBERS = ("start_ns", "first_ns", "last_ns", "end_ns", "input_tokens", "tokens", "cached_tokens")
_FIELDS = {*_PINS, *_NUMBERS, "finish"}
_EMPTY_IDS = digest([])
_EMPTY_STREAM = sha256(b"").hexdigest()
_LIMIT = 2**31 - 1
_MS = 10**6
_SECOND = 10**9


def _ms(values):
    return {
        k: v if k == "n" or v is None else float(v / _MS)
        for k, v in fixed._distribution(values).items()
    }


def _round(samples, concurrency, max_tokens):
    require(
        type(concurrency) is int
        and type(samples) is list
        and 1 <= concurrency <= len(samples)
        and type(max_tokens) is int
        and 1 <= max_tokens <= _LIMIT,
        "invalid concurrency, request count or token limit",
    )
    events, inputs, outputs = [], [], []
    latency = {k: [] for k in fixed._LATENCIES}
    unknown = 0
    for row in samples:
        require(type(row) is list and len(row) == len(_NUMBERS), "incomplete streaming sample")
        start, first, last, end, size, count, hits = row
        require(
            all(type(n) is int for n in row[:-1])
            and 0 <= start < first <= last <= end < 2**63
            and 1 <= size <= _LIMIT
            and 1 <= count <= max_tokens
            and (count == 1) == (first == last)
            and (hits is None or type(hits) is int and hits == 0),
            "invalid stream clock, token count or cache hit",
        )
        events.extend(((start, 1), (end, -1)))
        inputs.append(size)
        outputs.append(count)
        unknown += hits is None
        latency["ttft_p95_ms"].append(first - start)
        latency["e2e_p95_ms"].append(end - start)
        if count > 1:
            latency["tpot_p95_ms"].append(Fraction(last - first, count - 1))

    # Intervals are half open. Returning one connection and opening another
    # at the same clock tick cannot count as two simultaneous requests.
    events.sort()
    peak = active = 0
    for _, step in events:
        active += step
        peak = max(peak, active)
    require(peak == concurrency, "observed peak does not match requested concurrency")
    start, end = events[0][0], events[-1][0]
    elapsed = end - start
    return dict(
        concurrency=concurrency,
        peak_concurrency=peak,
        max_tokens=max_tokens,
        start_ns=start,
        end_ns=end,
        measured_ns=elapsed,
        requests=len(outputs),
        total_input_tokens=sum(inputs),
        total_output_tokens=sum(outputs),
        single_token=outputs.count(1),
        at_limit=outputs.count(max_tokens),
        wire_counts=dict(uncached=len(outputs) - unknown, unreported=unknown),
        requests_per_s=len(outputs) * _SECOND / elapsed,
        tokens_per_s=sum(outputs) * _SECOND / elapsed,
        ttft_ms=_ms(latency["ttft_p95_ms"]),
        tpot_ms=_ms(latency["tpot_p95_ms"]),
        e2e_ms=_ms(latency["e2e_p95_ms"]),
        samples_ns=samples,
    ), latency


def summarize(rows, *, concurrency, max_tokens, stop_ids=None):
    """Keep anonymous numbers for a later pooled P95. Never infer an inter-token clock."""
    require(type(rows) is list, "streaming request list required")
    seen, samples = set(), []
    for row in rows:
        require(
            type(row) is dict
            and row.keys() == (_FIELDS if stop_ids is None else _FIELDS | {"stop_id"})
            and (stop_ids is None or type(row["stop_id"]) is int and row["stop_id"] in stop_ids)
            and row["finish"] == "stop"
            and all(bound_sha(row[k]) for k in _PINS)
            and row["input_ids_sha256"] != _EMPTY_IDS
            and row["answer_sha256"] != _EMPTY_IDS
            and row["stream_sha256"] != _EMPTY_STREAM
            and row["request_sha256"] not in seen,
            "invalid, repeated or unfinished streaming request",
        )
        seen.add(row["request_sha256"])
        samples.append([row[k] for k in _NUMBERS])
    return _round(samples, concurrency, max_tokens)[0]


def _arm(name, runs, comparable, reasons):
    values = {k: [] for k in fixed._METRICS}
    pooled = {k: [] for k in fixed._LATENCIES}
    for run in runs:
        rebuilt, latency = _round(
            run.get("samples_ns"), run.get("concurrency"), run.get("max_tokens")
        )
        require(digest(run) == digest(rebuilt), "changed streaming summary")
        for key, work in (("requests_per_s", "requests"), ("tokens_per_s", "total_output_tokens")):
            values[key].append(Fraction(run[work] * _SECOND, run["measured_ns"]))
        for key, samples in latency.items():
            pooled[key].extend(samples)
            p95 = fixed._distribution(samples)["p95"]
            values[key].append(None if p95 is None else Fraction(p95, _MS))

    at_limit = sum(r["at_limit"] for r in runs)
    if at_limit:
        reasons.append(name + ".at_limit")
    centers, stability = {}, {}
    for key, xs in values.items():
        center = median(xs) if None not in xs else None
        spread = max(xs) / min(xs) if center is not None else None
        centers[key] = center
        stability[key] = float(spread) if spread is not None else None
        if key in comparable:
            if spread is None:
                reasons.append(name + ".unavailable." + key)
            elif spread > Fraction(11, 10):
                reasons.append(name + ".unstable." + key)
    elapsed = sum(r["measured_ns"] for r in runs)
    requests = sum(r["requests"] for r in runs)
    output = sum(r["total_output_tokens"] for r in runs)
    return (
        dict(
            median={k: float(x) if x is not None else None for k, x in centers.items()},
            max_over_min=stability,
            runs=[
                {k: v for k, v in run.items() if k not in ("samples_ns", "start_ns", "end_ns")}
                for run in runs
            ],
            peak_concurrency=max(r["peak_concurrency"] for r in runs),
            measured_ns=elapsed,
            requests=requests,
            total_input_tokens=sum(r["total_input_tokens"] for r in runs),
            total_output_tokens=output,
            pooled_rates=dict(
                requests_per_s=requests * _SECOND / elapsed,
                tokens_per_s=output * _SECOND / elapsed,
            ),
            ttft_ms=_ms(pooled["ttft_p95_ms"]),
            tpot_ms=_ms(pooled["tpot_p95_ms"]),
            e2e_ms=_ms(pooled["e2e_p95_ms"]),
            single_token=sum(r["single_token"] for r in runs),
            at_limit=at_limit,
            wire_counts={k: sum(r["wire_counts"][k] for r in runs) for k in runs[0]["wire_counts"]},
        ),
        centers,
        pooled,
    )


def compare(controls, candidates, *, same_tokenizer):
    """Use all measured repeats. Check medians and pooled work and request tails separately."""
    require(
        type(same_tokenizer) is bool
        and type(controls) is list
        and type(candidates) is list
        and 3 <= len(controls) == len(candidates) <= 10
        and all(type(run) is dict for run in controls + candidates),
        "need three to ten paired streaming rounds",
    )
    comparable = (
        fixed._METRICS if same_tokenizer else ("requests_per_s", "ttft_p95_ms", "e2e_p95_ms")
    )
    reasons = []
    control, left, a = _arm("control", controls, comparable, reasons)
    candidate, right, b = _arm("candidate", candidates, comparable, reasons)
    require(
        len({(r["concurrency"], r["max_tokens"], r["requests"]) for r in controls + candidates})
        == 1,
        "different concurrency, token limit or request count",
    )
    ratios = dict.fromkeys(fixed._METRICS)
    for key in comparable:
        x, y = left[key], right[key]
        if x is not None and y is not None:
            ratios[key] = float(y / x)
            regressed = y < x if key in fixed._RATES else y > x
            if regressed:
                reasons.append("regression." + key)
    pooled = risk.rewrite(
        dict(control=dict(runs=controls), candidate=dict(runs=candidates)),
        "control",
        "candidate",
        same_tokenizer,
    )
    tail = fixed._latency_panel(a, b, same_tokenizer)
    for key, panel in {**pooled, **tail}.items():
        if panel and not panel["relative_pass"] and "regression." + key not in reasons:
            reasons.append("pooled_regression." + key)
    return dict(
        passed=not reasons,
        reasons=reasons,
        same_tokenizer=same_tokenizer,
        concurrency=controls[0]["concurrency"],
        max_tokens=controls[0]["max_tokens"],
        requests_per_round=controls[0]["requests"],
        rounds=len(controls),
        arms=dict(control=control, candidate=candidate),
        candidate_over_control=ratios,
        pooled=pooled,
        pooled_latency=tail,
    )
