"""Restricted synchronous, cumulative LLMEngine callback. No model or backend imports."""

from hashlib import sha256
import time
import uuid

from switch_trial import require
from switch_tuning import bound_sha


def _ids(values):
    require(
        type(values) in (list, tuple) and values and all(type(i) is int and i >= 0 for i in values),
        "invalid token IDs",
    )
    return tuple(values)


def _sampling(params, cap, stops):
    kind = params.output_kind
    require(
        getattr(kind, "name", kind) == "CUMULATIVE"
        and type(params.n) is int
        and params.n == 1
        and type(params.temperature) in (float, int)
        and params.temperature == 0
        and type(params.seed) is int
        and params.seed == 0
        and type(params.max_tokens) is int
        and params.max_tokens == cap
        and type(params.min_tokens) is int
        and params.min_tokens == 0
        and params.ignore_eos is False
        and params.detokenize is True
        and params.stop in (None, [], ())
        and _ids(params.stop_token_ids) == stops,
        "unexpected sampling or output mode",
    )


def _observe(item, prompt, previous, cap, stops, *, speculative):
    actual = _ids(item.prompt_token_ids)
    require(
        actual == prompt
        and type(item.num_cached_tokens) is int
        and item.num_cached_tokens == 0
        and type(item.finished) is bool
        and len(item.outputs) == 1,
        "engine input, cache or completion drift",
    )
    out = item.outputs[0]
    tokens = _ids(out.token_ids)
    require(
        type(out.index) is int
        and out.index == 0
        and type(out.text) is str
        and len(tokens) > len(previous)
        and (len(tokens) == len(previous) + 1 or (speculative and bool(previous)))
        and tokens[: len(previous)] == previous
        and all(t not in stops for t in tokens[len(previous) : -1])
        and len(tokens) <= cap,
        "invalid visible token increment",
    )
    reason = out.finish_reason
    require(
        (not item.finished and reason is None and len(tokens) < cap and tokens[-1] not in stops)
        or (item.finished and reason == "stop" and tokens[-1] in stops)
        or (item.finished and reason == "length" and len(tokens) == cap),
        "unverified completion reason",
    )
    return tokens, actual, reason, not out.text.strip()


def bind(engine, sampling_factory, *, encode, sample_sha256, stop_ids):
    """Return a generate callback for one exclusively owned, already checked engine."""
    return _bind(engine, sampling_factory, encode, sample_sha256, stop_ids, None)


def _bind(engine, sampling_factory, encode, sample_sha256, stop_ids, observe_step):
    """Only the rank driver can reconcile speculative increments with worker steps."""
    add, step = engine.add_request, engine.step
    abort, busy = engine.abort_request, engine.has_unfinished_requests
    stops = _ids(stop_ids)
    require(
        bound_sha(sample_sha256)
        and len(set(stops)) == len(stops)
        and all(callable(fn) for fn in (add, step, abort, busy, sampling_factory, encode)),
        "need trusted synchronous engine, encoder, sampler and stop IDs",
    )

    def generate(texts, options, deadline_ns):
        def check_time():
            if time.perf_counter_ns() >= deadline_ns:
                raise TimeoutError("fixed batch expired")

        check_time()
        require(
            type(texts) is tuple
            and texts
            and all(type(s) is str and s for s in texts)
            and options.keys()
            == {"request_sha256", "max_tokens", "temperature", "seed", "ignore_eos"}
            and type(options["temperature"]) in (int, float)
            and options["temperature"] == 0
            and type(options["seed"]) is int
            and options["seed"] == 0
            and options["ignore_eos"] is False,
            "expected fixed greedy raw prompts",
        )
        keys, cap = options["request_sha256"], options["max_tokens"]
        require(
            type(keys) is tuple
            and all(map(bound_sha, keys))
            and len(texts) == len(keys) == len(set(keys))
            and type(cap) is int
            and cap > 0
            and busy() is False,
            "invalid requests or engine already busy",
        )
        prompts, samplers = [], []
        for text in texts:
            check_time()
            encoded = encode(text, add_special_tokens=False)
            prompts.append(_ids(getattr(encoded, "ids", encoded)))
            params = sampling_factory(
                n=1,
                seed=0,
                temperature=0.0,
                max_tokens=cap,
                min_tokens=0,
                ignore_eos=False,
                detokenize=True,
                stop_token_ids=list(stops),
            )
            _sampling(params, cap, stops)
            samplers.append(params)

        pending = {}
        outputs = [()] * len(keys)
        prefix = sample_sha256 + ":" + uuid.uuid4().hex + ":"
        require(busy() is False, "lost engine exclusivity")
        try:
            # Only the engine can admit a batch. Submit every slot before
            # stepping and leave simultaneous admission to the rank checker.
            for i, key in enumerate(keys):
                check_time()
                rid = prefix + key
                pending[rid] = i  # add_request may raise after registering the ID.
                add(rid, {"prompt_token_ids": list(prompts[i])}, samplers[i])
                _sampling(samplers[i], cap, stops)
            while pending:
                check_time()
                require(busy() is True, "engine lost an unfinished request")
                check_time()
                items = step()
                check_time()
                require(type(items) in (list, tuple), "expected a synchronous step")
                seen = set()
                for item in items:
                    check_time()
                    rid = item.request_id
                    require(rid in pending and rid not in seen, "unknown or repeated request")
                    seen.add(rid)
                    i = pending[rid]
                    _sampling(samplers[i], cap, stops)
                    tokens, actual, reason, empty = _observe(
                        item,
                        prompts[i],
                        outputs[i],
                        cap,
                        stops,
                        speculative=observe_step is not None,
                    )
                    delta = tokens[len(outputs[i]) :]
                    if observe_step is not None:
                        observe_step(i, len(delta))
                    check_time()
                    outputs[i] = tokens
                    if reason is not None:
                        del pending[rid]
                    for token in delta:
                        check_time()
                        yield dict(index=i, token_id=token)
                    if reason is not None:
                        check_time()
                        yield dict(
                            index=i,
                            prompt_sha256=sha256(texts[i].encode("utf-8")).hexdigest(),
                            input_ids=actual,
                            input_tokens=len(actual),
                            finish=reason,
                            empty=empty,
                            cached_tokens=item.num_cached_tokens,
                        )
            check_time()
            require(busy() is False, "engine did not drain")
            check_time()
        finally:
            failed = False
            for rid in pending:
                try:
                    abort(rid)
                except Exception:
                    failed = True
            require(not failed, "request cancellation failed; owner cleanup required")

    return generate
