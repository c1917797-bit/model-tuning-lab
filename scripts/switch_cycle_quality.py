"""Collect private three-arm quality originals from an explicitly trusted adapter.

The adapter owns real service, rank, clock and release attestations. Never infer
these from local CPU timing or load executable code from a quality request.
"""

from contextlib import contextmanager
from copy import deepcopy
from datetime import date
from pathlib import Path
import time

import switch_auto_quality as labels
import switch_large_quality as large
import switch_rewrite_preflight as prep
import switch_rewrite_quality as quality
import switch_rewrite_vllm as vllm
from switch_rewrite_separation import fingerprint
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


class _MissingLabels(ValueError):
    pass


def _prepare(plan, observation, request):
    require(
        type(request) is dict
        and request.keys() <= {"spec", "paths", "contract_sha256", "sensitive_categories"},
        "unexpected cycle quality request",
    )
    paths = request.get("paths")
    require(paths is None or type(paths) is dict, "need local quality paths")
    if not request.get("spec") or not paths or any(not paths.get(ds) for ds in quality.DATASETS):
        raise _MissingLabels("missing independent quality datasets")
    quality._fields(paths, " ".join(quality.DATASETS))
    spec = deepcopy(request["spec"])
    quality._spec(spec)
    records = {}
    for ds, path in paths.items():
        try:
            rows, pin = labels._read(path, ds)
        except FileNotFoundError:
            raise _MissingLabels("missing quality file") from None
        require(pin == spec["datasets"][ds]["dataset_sha256"], "quality labels changed")
        if not all(labels._text(r.get("answer")) for r in rows):
            raise _MissingLabels("unlabelled quality records")
        records[ds] = rows
    paths = {ds: str(Path(p).absolute()) for ds, p in paths.items()}
    contract, refs, scorer = large._prepare(
        plan, observation, spec, paths, deepcopy(request.get("sensitive_categories", ["sensitive"]))
    )
    prompts = {}
    for ds, rows in records.items():
        prompts[ds] = tuple(
            r["question"] if ds == "business" else scorer["build_case"](ds, r)[0] for r in rows
        )
        require(
            [quality.text_pin(p) for p in prompts[ds]]
            == [s["prompt_sha256"] for s in contract["samples"][ds]],
            "quality prompt drift",
        )
    return contract, refs, scorer, prompts, paths


def freeze(plan, observation, request):
    """Keep the original large-quality contract. Pin digest(result) independently."""
    return _prepare(plan, observation, request)[0]


def _score(ds, reply, samples, refs, scorer, cap, tokens, seen):
    quality._fields(reply, "run_sha256 rows")
    require(
        type(reply["rows"]) is list and len(reply["rows"]) == len(samples),
        "incomplete quality round",
    )
    rows = []
    for r, sample, ref in zip(reply["rows"], samples, refs):
        quality._fields(r, "prompt_sha256 input_ids response_text output_tokens finish_reason ok")
        seq, text, count = r["input_ids"], r["response_text"], r["output_tokens"]
        require(
            r["ok"] is True
            and r["prompt_sha256"] == sample["prompt_sha256"]
            and type(seq) in (tuple, list)
            and seq
            and len(seq) + cap <= tokens["max_position_embeddings"]
            and all(type(i) is int and 0 <= i < tokens["vocab_size"] for i in seq)
            and type(text) is str
            and type(count) is int
            and 0 < count <= cap
            and r["finish_reason"] in ("stop", "length")
            and (r["finish_reason"] != "length" or count == cap),
            "quality input, termination or execution mismatch",
        )
        # Check the effective IDs, not just equal lengths. The external run
        # original must retain these IDs; the replay format stores only lengths.
        prompt, ids = sample["prompt_sha256"], digest(seq)
        require(
            seen.setdefault(("prompt", prompt), ids) == ids
            and seen.setdefault(("ids", ids), prompt) == prompt,
            "effective quality input drift",
        )
        if ds == "business":
            prediction = text.strip()
            correct = prediction == ref
        else:
            prediction, correct = scorer["score_case"](ds, text, ref)
        rows.append(
            dict(
                id=sample["id"],
                prompt_sha256=prompt,
                reference_sha256=sample["reference_sha256"],
                ok=True,
                response_text=text,
                response_sha256=quality.text_pin(text),
                prediction_sha256=quality.text_pin(prediction),
                correct=correct,
                input_tokens=len(seq),
                output_tokens=count,
                finish_reason=r["finish_reason"],
            )
        )
    return rows


def _capture(plan, observation, prepared, activate):
    contract, refs, scorer, prompts, paths = prepared
    spec, pin = contract["spec"], digest(contract)
    claimed = set(observation["proofs"])
    claimed.update(map(fingerprint, observation["receipts"] + observation["groups"]))

    def claim(value):
        require(bound_sha(value) and fingerprint(value) not in claimed, "reused quality execution")
        claimed.add(fingerprint(value))

    after = observation["released_ns"]
    arms, inputs = {}, {}
    for name in large.ARMS:
        arm = plan["arms"][name]
        tokens = plan["preflight"]["tokens"][prep.ROLES[name]]
        seen = inputs.setdefault(arm["tokenizer_sha256"], {})
        binding = dict(
            **contract["arms"][name],
            scope=contract["scope"],
            contract_sha256=pin,
            collector_sha256=script_id("switch_cycle_quality.py"),
            environment_sha256=spec["environment_sha256"],
            template_sha256=spec["template_sha256"],
            generation=spec["generation"],
            clock_sha256=observation["clock_sha256"],
        )
        datasets = {}
        complete = False
        with activate(name, deepcopy(arm), deepcopy(binding)) as (active, generate):
            quality._fields(
                active,
                " ".join(binding) + " fresh released start_ns service_sha256"
                " lease_sha256 canary_sha256 rank_proofs",
            )
            require(
                callable(generate)
                and active["fresh"] is True
                and active["released"] is False
                and digest({k: active[k] for k in binding}) == digest(binding)
                and type(active["start_ns"]) is int
                and active["start_ns"] > after
                and type(active["rank_proofs"]) is list
                and len(active["rank_proofs"]) == binding["devices"],
                "quality activation, ranks or clock mismatch",
            )
            for key in ("service_sha256", "lease_sha256", "canary_sha256"):
                claim(active[key])
            for proof in active["rank_proofs"]:
                claim(proof)
            initial = deepcopy(active)
            for ds in quality.DATASETS:
                runs = datasets[ds] = []
                for n in range(1, 4):
                    generation = deepcopy(spec["generation"])
                    reply = generate(ds, n, prompts[ds], generation)
                    require(
                        digest(active) == digest(initial)
                        and digest(generation) == digest(spec["generation"]),
                        "live quality settings drift",
                    )
                    quality._fields(reply, "run_sha256 rows")
                    claim(reply["run_sha256"])
                    rows = _score(
                        ds,
                        reply,
                        contract["samples"][ds],
                        refs[ds],
                        scorer,
                        generation["max_output_tokens"],
                        tokens,
                        seen,
                    )
                    runs.append(
                        dict(
                            round=n,
                            run_sha256=reply["run_sha256"],
                            raw_sha256=digest(rows),
                            rows=rows,
                        )
                    )
            complete = True
        require(complete, "incomplete quality service")
        end, release = active.get("end_ns"), active.get("release_sha256")
        require(
            type(end) is int
            and end > initial["start_ns"]
            and digest(active)
            == digest(dict(initial, released=True, end_ns=end, release_sha256=release)),
            "missing or changed quality release",
        )
        claim(release)
        arms[name] = dict(
            {k: deepcopy(active[k]) for k in quality._SERVICE.split() if k != "datasets"},
            datasets=datasets,
        )
        after = end
    return dict(
        contract=contract,
        contract_sha256=pin,
        paths=paths,
        execution=dict(contract_sha256=pin, evaluated_on=date.today().isoformat(), arms=arms),
    )


def collect(plan, observation, request=None, *, activate=None):
    """Generate 27 independent runs, then rescore via the ordinary large-pair replay."""

    def missing(reason):
        return dict(quality=dict(large.assess(None, None), reason=reason), evidence=None)

    if request is None:
        return missing("missing_labels")
    try:
        prepared = _prepare(plan, observation, request)
    except _MissingLabels:
        return missing("missing_labels")
    if request.get("contract_sha256") is None:
        return missing("missing_contract_pin")
    require(digest(prepared[0]) == request["contract_sha256"], "different frozen quality contract")
    if activate is None:
        return missing("missing_engine")
    require(callable(activate), "need a trusted quality engine adapter")
    evidence = _capture(plan, observation, prepared, activate)
    return dict(quality=large.assess(plan, observation, evidence), evidence=evidence)


def _live(deadline):
    if time.perf_counter_ns() >= deadline:
        raise TimeoutError("quality deadline exceeded")


def _with_string_stop(engine, sampler, texts, encode, options, stops, strings, deadline):
    """GSM8K requires a native string stop, forbidden by the performance callback."""
    cap = options["max_tokens"]
    expected = dict(
        n=1,
        seed=0,
        temperature=0.0,
        max_tokens=cap,
        min_tokens=0,
        ignore_eos=False,
        detokenize=True,
        stop=list(strings),
        stop_token_ids=list(stops),
        include_stop_str_in_output=False,
    )
    pending = {}
    results = [None] * len(texts)

    def check_params(params):
        require(
            getattr(params.output_kind, "name", params.output_kind) == "CUMULATIVE"
            and all(
                type(getattr(params, k)) is type(v) and getattr(params, k) == v
                for k, v in expected.items()
            ),
            "quality sampling drift",
        )

    require(engine.has_unfinished_requests() is False, "quality engine busy")
    try:
        for i, rid in enumerate(options["request_sha256"]):
            ids = encode(texts[i], add_special_tokens=False)
            params = sampler(**deepcopy(expected))
            check_params(params)
            _live(deadline)
            pending[rid] = (i, ids, params)
            engine.add_request(rid, {"prompt_token_ids": list(ids)}, params)
            check_params(params)
        while pending:
            _live(deadline)
            require(engine.has_unfinished_requests() is True, "missing quality request")
            _live(deadline)
            items = engine.step()
            _live(deadline)
            seen = set()
            for item in items:
                rid = item.request_id
                require(rid in pending and rid not in seen, "unexpected quality response")
                seen.add(rid)
                i, ids, params = pending[rid]
                check_params(params)
                require(
                    vllm._ids(item.prompt_token_ids) == ids
                    and type(item.num_cached_tokens) is int
                    and item.num_cached_tokens == 0
                    and type(item.finished) is bool
                    and len(item.outputs) == 1,
                    "changed quality input or sampling",
                )
                if not item.finished:
                    continue
                out = item.outputs[0]
                tokens = vllm._ids(out.token_ids)
                require(
                    type(out.index) is int
                    and out.index == 0
                    and type(out.text) is str
                    and len(tokens) <= cap
                    and not any(t in stops for t in tokens[:-1])
                    and not any(s in out.text for s in strings)
                    and (
                        (out.finish_reason == "length" and len(tokens) == cap)
                        or (
                            out.finish_reason == "stop"
                            and (tokens[-1] in stops or out.stop_reason in strings)
                        )
                    ),
                    "incomplete or invalid quality stop",
                )
                results[i] = (
                    ids,
                    tokens,
                    out.finish_reason,
                    out.text,
                    getattr(out, "stop_reason", None),
                )
                del pending[rid]
        require(engine.has_unfinished_requests() is False, "quality engine did not drain")
    finally:
        failed = False
        for rid in pending:
            try:
                engine.abort_request(rid)
            except Exception:
                failed = True
        require(not failed, "quality cancellation failed")
    return results


def _events(callback, texts, options, deadline):
    """Consume the live ID stream; timings here never enter a performance receipt."""
    tokens = [[] for _ in texts]
    results = [None] * len(texts)
    stream = callback(texts, options, deadline)
    try:
        for event in stream:
            _live(deadline)
            i = event["index"]
            require(
                type(i) is int and 0 <= i < len(texts) and results[i] is None,
                "invalid quality slot",
            )
            if "token_id" in event:
                tokens[i].append(event["token_id"])
                continue
            ids, output = vllm._ids(event["input_ids"]), vllm._ids(tokens[i])
            require(
                event["prompt_sha256"] == quality.text_pin(texts[i])
                and event["input_tokens"] == len(ids)
                and event["cached_tokens"] == 0
                and event["finish"] in ("stop", "length"),
                "invalid quality completion",
            )
            results[i] = (ids, output, event["finish"], event["empty"], None)
    finally:
        stream.close()
    require(all(results), "missing quality completion")
    return results


def bind(factory, *, audit, timeout_s):
    """Adapt an authorized synchronous engine factory to collect(..., activate=...)."""
    require(
        callable(factory) and callable(audit) and type(timeout_s) is int and timeout_s > 0,
        "need trusted quality factory, private audit sink and positive timeout",
    )

    @contextmanager
    def activate(name, arm, binding):
        with factory(name, arm, binding) as (active, engine, sampler, tokenizer, stop_ids):
            stops = vllm._ids(stop_ids)
            require(
                len(set(stops)) == len(stops)
                and (
                    "stop_contract" not in arm or stops == tuple(arm["stop_contract"]["stop_ids"])
                ),
                "different effective token stops",
            )

            def encode(text, *, add_special_tokens):
                ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
                return vllm._ids(getattr(ids, "ids", ids))

            def generate(ds, n, prompts, generation):
                started = time.perf_counter_ns()
                deadline = started + timeout_s * 10**9
                outputs, rows = [], []
                width = generation["concurrency"]
                for start in range(0, len(prompts), width):
                    _live(deadline)
                    batch = prompts[start : start + width]
                    texts = tuple(
                        tokenizer.apply_chat_template(
                            [dict(role="user", content=p)],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=generation["enable_thinking"],
                        )
                        for p in batch
                    )
                    sample = digest([active["service_sha256"], ds, n, start])
                    options = dict(
                        request_sha256=tuple(digest([sample, i]) for i in range(len(batch))),
                        max_tokens=generation["max_output_tokens"],
                        temperature=generation["temperature"],
                        seed=generation["seed"],
                        ignore_eos=generation["ignore_eos"],
                    )
                    strings = generation["stop"][ds]
                    if strings:
                        result = _with_string_stop(
                            engine, sampler, texts, encode, options, stops, strings, deadline
                        )
                    else:
                        callback = vllm.bind(
                            engine, sampler, encode=encode, sample_sha256=sample, stop_ids=stops
                        )
                        result = _events(callback, texts, options, deadline)
                    for prompt, (ids, output, finish, proof, stop) in zip(batch, result):
                        visible = (
                            output[:-1] if finish == "stop" and output[-1] in stops else output
                        )
                        text = tokenizer.decode(list(visible), skip_special_tokens=True)
                        if strings:
                            if stop in strings:
                                require(stop in text, "missing explicit quality stop")
                                text = text.split(stop, 1)[0]
                            require(text == proof, "quality detokenization mismatch")
                        else:
                            require((not text.strip()) is proof, "quality detokenization mismatch")
                        rows.append(
                            dict(
                                prompt_sha256=quality.text_pin(prompt),
                                input_ids=list(ids),
                                ok=True,
                                response_text=text,
                                output_tokens=len(output),
                                finish_reason=finish,
                            )
                        )
                        outputs.append(list(output))
                _live(deadline)
                raw = dict(
                    name=name,
                    dataset=ds,
                    round=n,
                    active=deepcopy(active),
                    rows=rows,
                    output_ids=outputs,
                    stop_ids=list(stops),
                    start_ns=started,
                    end_ns=time.perf_counter_ns(),
                )
                pin = digest(raw)
                require(
                    audit(raw) == pin and digest(raw) == pin, "unverified private quality original"
                )
                _live(deadline)
                return dict(run_sha256=pin, rows=rows)

            yield active, generate

    return activate
