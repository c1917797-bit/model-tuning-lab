"""Exercise fixed-width step validation with real, tiny, local Qwen3 CPU calls."""

import argparse
import json
from time import perf_counter_ns

import switch_rewrite_cpu as cpu
from switch_trial import digest, require, script_id


def _settings():
    # These are limits for the trace checker only. No runtime is provisioned.
    return dict(
        tp=1,
        dp=1,
        pp=1,
        batch=16,
        concurrency=16,
        max_num_seqs=16,
        max_num_batched_tokens=160,
        max_model_len=32,
        prefill_chunk=32,
        prefix_cache=0,
        graph=0,
        gdn=0,
        mtp=0,
        kv_cache_gib=1,
    )


def _observed(model, ids, cache):
    """Require one actual model invocation and check its tensor rows at the boundary."""
    seen = []

    def observe(module, args, kwargs, output):
        x = kwargs["input_ids"]
        require(
            module is model
            and not args
            and x.device.type == "cpu"
            and kwargs["past_key_values"] is cache
            and kwargs["use_cache"] is True
            and x.shape == output.logits.shape[:2],
            "unexpected local forward",
        )
        seen.append(x.tolist())

    with model.register_forward_hook(observe, with_kwargs=True):
        start = perf_counter_ns()
        prediction, kv, updated = cpu._forward(model, ids, cache)
        end = perf_counter_ns()
    require(
        len(seen) == 1 and seen[0] == ids and len(prediction) == len(ids),
        "one matching forward per execution step required",
    )
    return start, end, seen[0], prediction, kv, updated


def _capture(model, rows, refs, sample, activation, *, serial):
    """Return a private in-memory group, exact outputs and maximum KV error."""
    width = len(rows)
    require(width in cpu.metrics.WIDTHS and len(refs) == width, "unsupported CPU batch")
    reqs = [dict(request_sha256=digest(["synthetic-row", i]), tokens=0) for i in range(width)]
    answers = [[] for _ in rows]
    steps = []
    peak = 0.0
    dispatches = [[i] for i in range(width)] if serial else [list(range(width))]
    start = perf_counter_ns()
    for indices in dispatches:
        cache = None
        ids = [rows[i] for i in indices]
        expected = [refs[i] for i in indices]
        for step in range(cpu._STEPS):
            begin, end, actual, tokens, kv, cache = _observed(model, ids, cache)
            slots = []
            for i, seq, token in zip(indices, actual, tokens):
                req = reqs[i]
                emitted = perf_counter_ns()
                if step == 0:
                    req.update(
                        first_ns=emitted, input_tokens=len(seq), input_ids_sha256=digest(seq)
                    )
                else:
                    require(seq == [answers[i][-1]], "wrong CPU decode input")
                answers[i].append(token)
                req.setdefault("visible_ns", []).append(emitted)
                req.update(last_ns=emitted, tokens=len(answers[i]))
                slots.append([i, len(seq) if step == 0 else 0, 0, 1])
            steps.append(dict(start_ns=begin, end_ns=end, slots=slots))
            peak = max(peak, cpu._compare(tokens, kv, expected, step))
            ids = [[token] for token in tokens]
        for i in indices:
            reqs[i]["end_ns"] = perf_counter_ns()

    pins = [[i, r["request_sha256"], r["input_ids_sha256"]] for i, r in enumerate(reqs)]
    rank = dict(rank=0, replica=0, stage=0, lane=0, inputs_sha256=digest(pins), steps=steps)
    trace = dict(
        schema="switch-rewrite-execution/v1",
        sample_sha256=sample,
        activation_sha256=activation,
        group_index=0,
        ranks=[rank],
    )
    return dict(start_ns=start, requests=reqs, execution=trace), answers, peak


def _check(group, sample, activation):
    from switch_rewrite_execution import verify

    return verify(group, _settings(), chunked=False, sample=sample, activation=activation, index=0)


def _trial(model, runtime, rows, refs, *, serial):
    width = len(rows)
    sample = digest(["local-cpu", width, serial, perf_counter_ns()])
    activation = digest(["diagnostic", runtime, sample])
    group, answers, error = _capture(model, rows, refs, sample, activation, serial=serial)
    rejection = None
    try:
        topology = _check(group, sample, activation)
    except ValueError as exc:
        if (
            not serial
            or width == 1
            or str(exc) not in ("unbalanced or split first batch", "rank used different inputs")
        ):
            raise
        rejection = str(exc)
    else:
        require(topology == ((0, 0, 0),), "wrong CPU rank layout")
    require(bool(rejection) == (serial and width > 1), "serial decomposition incorrectly accepted")
    steps = group["execution"]["ranks"][0]["steps"]
    counts = [len(s["slots"]) for s in steps]
    require(
        counts == ([1] * (cpu._STEPS * width) if serial else [width] * cpu._STEPS),
        "wrong observed step count",
    )
    return answers, dict(
        verified=rejection is None,
        rejection=rejection,
        calls=len(steps),
        first_step_width=counts[0],
        prefill_calls=sum(s["slots"][0][1] > 0 for s in steps),
        decode_calls=sum(s["slots"][0][1] == 0 for s in steps),
        max_kv_abs=error,
    )


def diagnose():
    """Verify one full batch and one serial run per width against a single-row oracle."""
    rows = list(cpu._samples().values())[: max(cpu.metrics.WIDTHS)]
    batches = []
    with cpu._model() as (model, runtime):
        refs = [cpu._reference(model, ids) for ids in rows]
        for n in cpu.metrics.WIDTHS:
            args = (model, runtime, rows[:n], refs[:n])
            fixed, ok = _trial(*args, serial=False)
            split, negative = _trial(*args, serial=True)
            require(fixed == split == [ref["answer"] for ref in refs[:n]], "output mismatch")
            batches.append(dict(batch=n, output_consistent=True, fixed=ok, serial=negative))
    return dict(
        schema="switch-rewrite-step-cpu/v1",
        scope="cpu_diagnostic",
        synthetic=True,
        runtime=runtime,
        script_sha256=script_id("switch_rewrite_step_cpu.py"),
        verifier_sha256=script_id("switch_rewrite_execution.py"),
        batches=batches,
        serial_rejected=[b["batch"] for b in batches if not b["serial"]["verified"]],
        output_tokens_per_request=cpu._STEPS,
        finish="length",
        front_gate=False,
        production_corpus_used=False,
        performance_evidence=False,
        service_evidence=False,
        quality_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(diagnose(), allow_nan=False, indent=2))
