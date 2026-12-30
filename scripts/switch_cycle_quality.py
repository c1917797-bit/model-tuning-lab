"""Collect private three-arm quality originals from an explicitly trusted adapter.

The adapter owns real service, rank, clock and release attestations. Never infer
these from local CPU timing or load executable code from a quality request.
"""

from contextlib import contextmanager
from copy import deepcopy
from datetime import date
from pathlib import Path
import time
import uuid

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
        if ds in ("mmlu", "humaneval") and "score_batch" in scorer:
            # Defer isolated grading until all three engine leases have closed.
            prediction, correct = text, None
        elif ds == "business":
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


def _capture(plan, observation, prepared, activate, *, datasets_to_collect=quality.DATASETS):
    contract, refs, scorer, prompts, paths = prepared
    require(
        datasets_to_collect == quality.DATASETS
        or (
            bool(datasets_to_collect)
            and len(set(datasets_to_collect)) == len(datasets_to_collect)
            and set(datasets_to_collect) <= {"gsm8k", "longbenchv2", "mmlu", "humaneval"}
            and set(datasets_to_collect) == set(contract["samples"])
            and contract["schema"] == "switch-public-diagnostic/v1"
            and contract["business_pending"] is True
        ),
        "partial collection is only available to a public diagnostic",
    )
    paired = "arm_templates" in contract
    if paired:
        templates = deepcopy(contract["arm_templates"])
        require(
            datasets_to_collect != quality.DATASETS
            and type(templates) is dict
            and templates.keys() == set(large.ARMS)
            and all(map(bound_sha, templates.values()))
            and templates["new_native"] == templates["new_optimized"]
            and digest(templates) == contract["spec"]["template_sha256"],
            "invalid public arm templates",
        )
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
        profile, cfg = prep._layout(plan["preflight"]["profiles"], name)
        require(
            prep.settings(cfg, profile.get("chunked_prefill", True))
            == contract["arms"][name]["settings_sha256"],
            "different quality engine configuration",
        )
        binding = dict(
            **contract["arms"][name],
            mtp=cfg["mtp"],
            scope=contract["scope"],
            contract_sha256=pin,
            collector_sha256=script_id("switch_cycle_quality.py"),
            environment_sha256=spec["environment_sha256"],
            template_sha256=templates[name] if paired else spec["template_sha256"],
            generation=spec["generation"],
            clock_sha256=observation["clock_sha256"],
        )
        if paired:
            binding["paired_template"] = True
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
            for ds in datasets_to_collect:
                runs = datasets[ds] = []
                for n in range(1, 4):
                    generation = deepcopy(spec["generation"])
                    reply = generate(ds, n, prompts[ds], generation)
                    require(
                        digest(active) == digest(initial)
                        and digest(generation) == digest(spec["generation"]),
                        "live quality settings drift",
                    )
                    extra = {}
                    if paired:
                        quality._fields(reply, "run_sha256 rows rendering")
                        rendering = reply["rendering"]
                        quality._fields(
                            rendering, "rendered_sha256 roundtrip_exact prompt_preserved"
                        )
                        require(
                            bound_sha(rendering["rendered_sha256"])
                            and type(rendering["roundtrip_exact"]) is bool
                            and type(rendering["prompt_preserved"]) is bool,
                            "invalid public rendering evidence",
                        )
                        extra["rendering"] = deepcopy(rendering)
                        reply = dict(run_sha256=reply["run_sha256"], rows=reply["rows"])
                    quality._fields(reply, "run_sha256 rows")
                    claim(reply["run_sha256"])
                    rows = _score(
                        ds,
                        reply,
                        contract["samples"][ds],
                        refs[ds],
                        scorer,
                        generation.get("output_limits", {}).get(
                            ds, generation["max_output_tokens"]
                        ),
                        tokens,
                        seen,
                    )
                    runs.append(
                        dict(
                            round=n,
                            run_sha256=reply["run_sha256"],
                            raw_sha256=digest(rows),
                            rows=rows,
                            **extra,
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


def _cumulative(engine, sampler, texts, encode, options, stops, strings, deadline, mtp):
    """Keep accepted ID increments per slot, never synthesize per-token timing or rank steps."""
    cap = options["max_tokens"]
    keys = options["request_sha256"]
    require(
        type(texts) is tuple
        and texts
        and all(type(s) is str and s for s in texts)
        and type(keys) is tuple
        and all(map(bound_sha, keys))
        and len(texts) == len(keys) == len(set(keys))
        and type(cap) is int
        and cap > 0
        and type(options["temperature"]) in (int, float)
        and options["temperature"] == 0
        and type(options["seed"]) is int
        and options["seed"] == 0
        and options["ignore_eos"] is False,
        "invalid quality prompts or sampling",
    )
    expected = dict(
        n=1,
        seed=0,
        temperature=0.0,
        max_tokens=cap,
        min_tokens=0,
        ignore_eos=False,
        detokenize=True,
        stop_token_ids=list(stops),
    )
    if strings:
        expected.update(stop=list(strings), include_stop_str_in_output=False)
    pending = {}
    results = [None] * len(texts)
    prefixes = [()] * len(texts)
    increments = [[] for _ in texts]

    def check_params(params):
        if not strings:
            return vllm._sampling(params, cap, stops)
        require(
            getattr(params.output_kind, "name", params.output_kind) == "CUMULATIVE"
            and all(
                type(getattr(params, k)) is type(v) and getattr(params, k) == v
                for k, v in expected.items()
            ),
            "quality sampling drift",
        )

    require(engine.has_unfinished_requests() is False, "quality engine busy")
    prefix = uuid.uuid4().hex + ":"
    try:
        for i, key in enumerate(keys):
            _live(deadline)
            rid = prefix + key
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
            require(type(items) in (list, tuple), "expected a synchronous quality step")
            seen = set()
            for item in items:
                _live(deadline)
                rid = item.request_id
                require(rid in pending and rid not in seen, "unexpected quality response")
                seen.add(rid)
                i, ids, params = pending[rid]
                check_params(params)
                previous = prefixes[i]
                if not strings:
                    tokens, actual, reason, empty = vllm._observe(
                        item, ids, previous, cap, stops, speculative=mtp > 0
                    )
                    delta = len(tokens) - len(previous)
                    require(delta <= 1 + mtp, "quality decode exceeds reviewed MTP width")
                    prefixes[i] = tokens
                    increments[i].append(delta)
                    if reason is not None:
                        results[i] = (actual, tokens, reason, empty, None)
                        del pending[rid]
                    continue
                # String stops may buffer visible text. Audit the cumulative IDs
                # independently and verify the stripped text only at completion.
                require(
                    vllm._ids(item.prompt_token_ids) == ids
                    and type(item.num_cached_tokens) is int
                    and item.num_cached_tokens == 0
                    and type(item.finished) is bool
                    and len(item.outputs) == 1,
                    "changed quality input or sampling",
                )
                out = item.outputs[0]
                tokens = vllm._ids(out.token_ids)
                require(
                    type(out.index) is int
                    and out.index == 0
                    and type(out.text) is str
                    and len(previous) < len(tokens) <= cap
                    # Preserve the final-only string-stop response. Once actual
                    # steps are exposed they must obey the reviewed decode width.
                    and (
                        (not previous and item.finished)
                        or len(tokens) - len(previous) <= (1 + mtp if previous else 1)
                    )
                    and tokens[: len(previous)] == previous
                    and not any(t in stops for t in tokens[len(previous) : -1])
                    and not any(s in out.text for s in strings),
                    "invalid quality string stop or cumulative prefix",
                )
                prefixes[i] = tokens
                increments[i].append(len(tokens) - len(previous))
                if not item.finished:
                    require(
                        out.finish_reason is None and len(tokens) < cap and tokens[-1] not in stops,
                        "unterminated quality stop",
                    )
                    continue
                require(
                    (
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
    require(all(results), "missing quality completion")
    return results, increments


def bind(factory, *, audit, timeout_s):
    """Adapt an authorized synchronous engine factory to collect(..., activate=...)."""
    require(
        callable(factory) and callable(audit) and type(timeout_s) is int and timeout_s > 0,
        "need trusted quality factory, private audit sink and positive timeout",
    )

    @contextmanager
    def activate(name, arm, binding):
        mtp = binding.get("mtp", 0)
        require(type(mtp) is int and mtp >= 0, "invalid quality MTP width")
        paired = binding.get("paired_template", False)
        require(type(paired) is bool, "invalid public rendering mode")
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
                outputs, rows, increments = [], [], []
                rendered_pins = []
                roundtrip_exact = prompt_preserved = True
                width = generation["concurrency"]
                if ds == "mmlu":
                    require(
                        generation.get("output_limits", {}).get(ds) == 1
                        and all(
                            any(
                                len(encode(prefix + choice, add_special_tokens=False)) == 1
                                for prefix in ("", " ")
                            )
                            for choice in "ABCD"
                        ),
                        "MMLU requires a single-token option for every choice",
                    )
                for start in range(0, len(prompts), width):
                    _live(deadline)
                    batch = prompts[start : start + width]
                    texts = (
                        tuple(batch)
                        if ds in generation.get("raw_prompts", ())
                        else tuple(
                            tokenizer.apply_chat_template(
                                [dict(role="user", content=p)],
                                tokenize=False,
                                add_generation_prompt=True,
                                enable_thinking=generation["enable_thinking"],
                            )
                            for p in batch
                        )
                    )
                    sample = digest([active["service_sha256"], ds, n, start])
                    options = dict(
                        request_sha256=tuple(digest([sample, i]) for i in range(len(batch))),
                        max_tokens=generation.get("output_limits", {}).get(
                            ds, generation["max_output_tokens"]
                        ),
                        temperature=generation["temperature"],
                        seed=generation["seed"],
                        ignore_eos=generation["ignore_eos"],
                    )
                    strings = generation["stop"][ds]
                    result, deltas = _cumulative(
                        engine, sampler, texts, encode, options, stops, strings, deadline, mtp
                    )
                    increments.extend(deltas)
                    for prompt, rendered, (ids, output, finish, proof, stop) in zip(
                        batch, texts, result
                    ):
                        if paired:
                            # Verify the IDs actually returned by the synchronous engine.
                            # Preserve failures as negative evidence for the public comparator.
                            decoded = tokenizer.decode(
                                list(ids),
                                skip_special_tokens=False,
                                clean_up_tokenization_spaces=False,
                            )
                            require(type(decoded) is str, "missing decoded quality input")
                            rendered_pins.append(quality.text_pin(rendered))
                            roundtrip_exact &= decoded == rendered
                            prompt_preserved &= bool(prompt) and prompt in rendered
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
                    output_increments=increments,
                    stop_ids=list(stops),
                    start_ns=started,
                    end_ns=time.perf_counter_ns(),
                )
                if paired:
                    require(len(rendered_pins) == len(prompts) > 0, "incomplete public rendering")
                    raw["rendering"] = dict(
                        rendered_sha256=digest(rendered_pins),
                        roundtrip_exact=roundtrip_exact,
                        prompt_preserved=prompt_preserved,
                    )
                pin = digest(raw)
                require(
                    audit(raw) == pin and digest(raw) == pin, "unverified private quality original"
                )
                _live(deadline)
                reply = dict(run_sha256=pin, rows=rows)
                if paired:
                    reply["rendering"] = deepcopy(raw["rendering"])
                return reply

            yield active, generate

    return activate
