"""Fixed-batch ChatML collector. The caller owns an already trusted local engine."""

from copy import deepcopy
import hashlib
import time
import uuid

import switch_rewrite_metrics as metrics
import switch_rewrite_execution as execution
from switch_trial import digest, require
from switch_tuning import bound_sha, positive


_TOKEN = {"index", "token_id"}
_END = {"index", "prompt_sha256", "input_tokens", "finish", "empty", "cached_tokens"}
_OPTIONS = ("max_tokens", "temperature", "seed", "ignore_eos")
_CORE_PROOF = frozenset(
    {
        "arm_sha256",
        "sample_sha256",
        "activation_sha256",
        "settings_sha256",
        "measurement_purpose",
        "prefix_cache",
        "apply_chat_template",
        "add_special_tokens",
        "released",
        "quiescent",
        "peak_bytes",
        "read_execution",
    }
)


def _benchmark_metadata(active):
    """Reject explicit sampling even inside an adapter's optional runtime metadata."""
    if active.keys() <= _CORE_PROOF:
        return
    pending = [{k: v for k, v in active.items() if k not in _CORE_PROOF}]
    visited = set()
    while pending:
        obj = pending.pop()
        if id(obj) in visited:
            continue
        visited.add(id(obj))
        if isinstance(obj, dict):
            for key, value in obj.items():
                metrics.check_benchmark_flag(str(key).strip().casefold(), value)
                if isinstance(value, (dict, list, tuple)):
                    pending.append(value)
        else:
            pending.extend(v for v in obj if isinstance(v, (dict, list, tuple)))


def _inputs(plan, prompts):
    """Verify all bytes once before activation, without adding templates or normalizing."""
    require(type(prompts) is dict and prompts.keys() == plan["prompts"].keys(), "prompt set drift")
    raw = prompts.copy()
    for key, text in raw.items():
        require(
            type(text) is str
            and text
            and hashlib.sha256(text.encode("utf-8")).hexdigest() == plan["prompts"][key],
            "raw ChatML input drift",
        )
    return raw


def _same_setting(current, frozen):
    # Python equates False with 0 and -0.0 with 0.0. The receipt digest does not.
    return (
        type(current) is type(frozen)
        and current == frozen
        and (type(frozen) is not float or current.hex() == frozen.hex())
    )


def _group(generate, texts, keys, hashes, options, timeout_ns, *, encoding=None, guard=None):
    """One synchronous batch call. Receipt times come only from the collector clock."""
    ids = [[] for _ in keys]
    inputs = [None for _ in keys]
    end_fields = _END if encoding is None else _END | {"input_ids"}
    rows = [
        dict(request_sha256=k, prompt_sha256=hashes[k], first_ns=None, last_ns=None) for k in keys
    ]
    traced = "request_sha256" in options
    if traced:
        for row in rows:
            row["visible_ns"] = []
    settings = options.copy()
    # These are scalars and an optional immutable tuple of request IDs.
    # Keep a plain dictionary for adapters, but do not wait until a generator's
    # finally block has restored it to check the settings in use.
    frozen = tuple(options.items())
    start = time.perf_counter_ns()
    deadline = start + timeout_ns
    stream = generate(texts, settings, deadline)
    try:
        # A materialized response would place TTFT after the entire decode.
        require(iter(stream) is stream, "need a live iterator")
        while True:
            require(time.perf_counter_ns() < deadline, "expired stream")
            try:
                event = next(stream)
            except StopIteration:
                break
            now = time.perf_counter_ns()
            require(now < deadline and type(event) is dict, "expired or invalid batch event")
            require(
                len(settings) == len(frozen)
                and all(
                    settings.get(k) is v or _same_setting(settings.get(k), v) for k, v in frozen
                ),
                "changed live generation settings",
            )
            if guard is not None:
                guard()
            i = event.get("index")
            require(
                type(i) is int and 0 <= i < len(rows) and "end_ns" not in rows[i],
                "invalid or completed batch slot",
            )
            row, tokens = rows[i], ids[i]
            if event.keys() == _TOKEN:
                token = event["token_id"]
                require(
                    type(token) is int and token >= 0 and len(tokens) < options["max_tokens"],
                    "invalid or excess token",
                )
                if not tokens:
                    row["first_ns"] = now
                row["last_ns"] = now
                if traced:
                    row["visible_ns"].append(now)
                tokens.append(token)
                continue
            require(
                event.keys() == end_fields
                and event["prompt_sha256"] == row["prompt_sha256"]
                and type(event["input_tokens"]) is int
                and event["input_tokens"] > 0
                and type(event["cached_tokens"]) is int
                and event["cached_tokens"] == 0
                and type(event["empty"]) is bool
                and event["finish"] in ("stop", "length", "prefill", "error")
                and (
                    event["finish"] != "prefill"
                    if tokens
                    else event["empty"] and event["finish"] in ("prefill", "error")
                ),
                "completion identity, cache or finish drift",
            )
            if encoding is not None:
                # The engine must expose the actual unpadded sequence used
                # for this slot. Copy before the caller can recycle its buffer.
                seq = event["input_ids"]
                expected = encoding["requests"][keys[i]]
                require(
                    type(seq) in (tuple, list)
                    and len(seq) == event["input_tokens"] == expected["input_tokens"],
                    "effective input size drift",
                )
                inputs[i] = tuple(seq)
            row.update(
                input_tokens=event["input_tokens"],
                finish=event["finish"],
                empty=event["empty"],
                end_ns=now,
            )
    finally:
        if hasattr(stream, "close"):
            stream.close()
    require(
        time.perf_counter_ns() < deadline
        and digest(settings) == digest(options)
        and all("end_ns" in row for row in rows),
        "incomplete, expired or changed batch",
    )
    # Hash after the last completion, outside the measured interval of this group.
    for row, tokens, seq in zip(rows, ids, inputs):
        row.update(tokens=len(tokens), answer_sha256=digest(tokens))
        if encoding is not None:
            require(
                all(type(i) is int and 0 <= i < encoding["vocab_size"] for i in seq)
                and all(i < encoding["vocab_size"] for i in tokens),
                "token outside vocabulary",
            )
            row["input_ids_sha256"] = digest(seq)
            require(
                row["input_ids_sha256"]
                == encoding["requests"][row["request_sha256"]]["input_ids_sha256"],
                "effective input IDs differ from preflight",
            )
    return dict(start_ns=start, requests=rows)


def _proof(active, sid, spec, released, settings=None, purpose=None):
    require(
        type(active) is dict
        and active.get("arm_sha256") == spec
        and active.get("sample_sha256") == sid
        and active.get("quiescent") is True
        and active.get("released") is released
        and active.get("prefix_cache") is False
        and active.get("apply_chat_template") is False
        and active.get("add_special_tokens") is False,
        "unverified activation, queue, cache, template or release",
    )
    if settings is not None:
        require(active.get("settings_sha256") == settings, "settings drift")
    if purpose:
        require(active.get("measurement_purpose") == purpose, "wrong measurement purpose")
        if purpose == "benchmark":
            _benchmark_metadata(active)
    proof = active.get("activation_sha256")
    require(bound_sha(proof), "missing activation identity")
    return proof


def _arm(plan, name, groups, raw, activate, seen, timeout_ns, *, purpose="benchmark"):
    spec = plan["arms"][name]
    identity = digest(spec)
    nonce = digest(uuid.uuid4().hex)
    options = {k: plan[k] for k in _OPTIONS}
    complete = False
    results = []
    settings, encoding = None, None
    traced = execution.required(plan)
    require(traced or purpose == "benchmark", "profiling requires worker steps")
    binding = dict(measurement_purpose=purpose, sample_nonce=nonce) if traced else {}
    sid = metrics.sample_id(identity, purpose, nonce) if traced else nonce
    require(seen.isdisjoint((nonce, sid)), "activation reuse")
    if traced:
        opposite = "msprof" if purpose == "benchmark" else "benchmark"
        require(metrics.sample_id(identity, opposite, nonce) not in seen, "activation reuse")
    expected = purpose if traced else None
    layout = None
    if "preflight" in plan:
        details = plan["preflight"]
        settings = details["settings_sha256"][name]
        encoding = details["tokens"]["old" if name == metrics.INCUMBENT else "new"]
    with activate(name, deepcopy(spec), sid) as (active, generate):
        proof = _proof(active, sid, identity, False, settings, expected)
        keys = (sid, proof, nonce) if traced else (sid, proof)
        require(len(set(keys)) == len(keys) and seen.isdisjoint(keys), "activation reuse")
        seen.update(keys)
        if traced:
            read = active.get("read_execution")
            require(callable(read), "missing rank trace reader")

        def guard():
            # A currently generating engine may legitimately be non-quiescent.
            # The full idle/release check still runs at the group boundary.
            require(
                active.get("arm_sha256") == identity
                and active.get("sample_sha256") == sid
                and active.get("activation_sha256") == proof
                and active.get("released") is False
                and active.get("prefix_cache") is False
                and active.get("apply_chat_template") is False
                and active.get("add_special_tokens") is False
                and (settings is None or active.get("settings_sha256") == settings)
                and (
                    not traced
                    or (
                        active.get("measurement_purpose") == expected
                        and active.get("read_execution") is read
                    )
                ),
                "live activation drift",
            )
            if expected == "benchmark":
                _benchmark_metadata(active)

        for index, keys in enumerate(groups):
            texts = tuple(raw[k] for k in keys)
            if traced:
                options = dict(options, request_sha256=tuple(keys))
            results.append(
                _group(
                    generate,
                    texts,
                    keys,
                    plan["prompts"],
                    options,
                    timeout_ns,
                    encoding=encoding,
                    guard=guard,
                )
            )
            if traced:
                group = results[-1]
                guard()
                require(
                    time.perf_counter_ns() < group["start_ns"] + timeout_ns, "expired rank trace"
                )
                group["execution"] = deepcopy(read(index))
                require(
                    time.perf_counter_ns() < group["start_ns"] + timeout_ns, "expired rank trace"
                )
                current = execution.check_group(plan, name, group, sid, proof, index)
                guard()
                require(layout is None or layout == current, "rank mapping drift")
                layout = current
            require(
                _proof(active, sid, identity, False, settings, expected) == proof,
                "activation drift",
            )
        complete = True
    # A context manager can suppress an exception. Never accept its partial work.
    require(
        complete and _proof(active, sid, identity, True, settings, expected) == proof,
        "missing release",
    )
    peaks = active["peak_bytes"]
    require(
        peaks is None
        if plan["scope"] == "cpu_diagnostic"
        else type(peaks) is list
        and len(peaks) == spec["devices"]
        and all(type(value) is int and value > 0 for value in peaks),
        "invalid peak accounting",
    )
    return dict(
        name=name,
        arm_sha256=identity,
        sample_sha256=sid,
        **binding,
        activation_sha256=proof,
        **({"settings_sha256": settings} if settings is not None else {}),
        quiescent=True,
        released=True,
        peak_bytes=deepcopy(peaks),
        groups=results,
    )


def capture(plan, prompts, activate, *, section="batches", prior=None, timeout_s=120, blocked=()):
    """Collect and verify one paired stage. Returns only a redacted receipt.

    activate(name, arm_spec, sample_sha256) yields (mutable_proof, generate).
    generate(tuple_of_raw_prompts, frozen_generation_options, absolute_deadline_ns)
    submits one fixed batch and yields one event per token, then one end per slot.
    The engine enforces the deadline on blocking calls and drains before exit.
    """
    plan, prior = deepcopy(plan), deepcopy(prior)
    control = metrics.CONTROL if prior is None else metrics.INCUMBENT
    schedule = metrics.check_stage(plan, control, section=section, prior=prior)
    require(
        type(plan.get("temperature")) in (float, int)
        and plan["temperature"] == 0
        and type(plan.get("seed")) is int
        and plan["seed"] == 0
        and plan.get("ignore_eos") is False,
        "expected frozen greedy generation with natural termination",
    )
    raw = _inputs(plan, prompts)
    require(positive(timeout_s) and callable(activate), "invalid engine or timeout")
    seconds, fraction = divmod(timeout_s, 1)
    timeout_ns = int(seconds) * 1_000_000_000 + int(fraction * 1_000_000_000)
    require(timeout_ns > 0, "sub-nanosecond deadline")
    seen = {digest(plan), *blocked}
    for spec in plan["arms"].values():
        seen.add(digest(spec))
        seen.update(v for k, v in spec.items() if k.endswith("_sha256") and type(v) is str)
    if prior is not None:
        last = prior["batches"][-1]["rounds"][-1][-1]["groups"][-1]
        require(
            time.perf_counter_ns() > max(r["end_ns"] for r in last["requests"]),
            "prior clock is newer than this collector",
        )
        seen.update(
            arm[key]
            for batch in prior["batches"]
            for pair in batch["rounds"]
            for arm in pair
            for key in ("sample_sha256", "activation_sha256", "sample_nonce")
            if key in arm
        )
    receipt = dict(
        schema=metrics.SCHEMA,
        scope=plan["scope"],
        section=section,
        plan_sha256=digest(plan),
        control=control,
        candidate=metrics.CANDIDATE,
        prior_sha256=digest(prior) if prior is not None else None,
        batches=[],
    )
    for cell in schedule:
        rounds = []
        for i in range(plan["warmups"] + plan["repeats"]):
            pair = []
            order = (control, metrics.CANDIDATE)
            for name in order if i % 2 == 0 else reversed(order):
                try:
                    pair.append(_arm(plan, name, cell["groups"], raw, activate, seen, timeout_ns))
                except Exception:
                    # Third-party errors can echo the original query or generated answer.
                    raise ValueError("fixed batch failed, expired or was not released") from None
            rounds.append(pair)
        receipt["batches"].append(dict(batch=cell["batch"], rounds=rounds))
    metrics.verify(plan, receipt, prior=prior, section=section)
    return receipt
