"""Replay a synthetic 80+1 fixed-batch stream on one tiny local CPU Qwen3."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from time import perf_counter_ns

from switch_cpu_draft import _OFFLINE
import switch_rewrite_capture as capture
import switch_rewrite_metrics as metrics
from switch_trial import digest, require, script_id


_STEPS = 3
_SEED = 719
_MAIN = 80
_START, _END = "<|im_start|>", "<|im_end|>"
_WORDS = [_START, _END, "system", "Z", "user", "assistant", *[f"{i:02}" for i in range(_MAIN + 1)]]


def _samples():
    """Finite toy vocabulary. Only these constructed strings have encodings."""
    vocab = {s: i for i, s in enumerate(_WORDS)}
    data = {}
    for i in range(_MAIN + 1):
        pieces = (_START, "system", "Z", _END, _START, "user", f"{i:02}", _END, _START, "assistant")
        data["".join(pieces)] = [vocab[s] for s in pieces]
    return data


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@contextmanager
def _model():
    previous = {k: os.environ.get(k) for k in _OFFLINE}
    os.environ.update(_OFFLINE)
    try:
        import torch

        require(torch.__version__ == "2.8.0+cpu", "requires local PyTorch 2.8.0+cpu")
        rng, threads = torch.get_rng_state(), torch.get_num_threads()
        try:
            import transformers
            from transformers.models.qwen3 import modeling_qwen3 as hf
            from switch_state_capture import weights

            require(transformers.__version__ == "4.57.6", "requires local Transformers 4.57.6")
            torch.set_num_threads(1)
            torch.default_generator.manual_seed(_SEED)
            with torch.device("cpu"), torch.inference_mode():
                config = hf.Qwen3Config(
                    vocab_size=len(_WORDS),
                    hidden_size=16,
                    intermediate_size=24,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    max_position_embeddings=32,
                    initializer_range=0.2,
                    attn_implementation="eager",
                    eos_token_id=None,
                )
                model = hf.Qwen3ForCausalLM(config).eval()
                require(
                    all(
                        t.device.type == "cpu" and t.dtype == torch.float32
                        for t in model.parameters()
                    ),
                    "CPU FP32 only",
                )
                runtime = dict(
                    torch=str(torch.__version__),
                    transformers=transformers.__version__,
                    device="cpu",
                    threads=torch.get_num_threads(),
                    seed=_SEED,
                    weights_sha256=weights(model),
                    config_sha256=digest(config.to_dict()),
                    script_sha256=script_id("switch_rewrite_cpu.py"),
                )
                yield model, runtime
        finally:
            torch.set_rng_state(rng)
            torch.set_num_threads(threads)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _plan(runtime, data):
    prompts = {digest(["synthetic", i]): text for i, text in enumerate(data)}
    keys = list(prompts)
    arms = {}
    for name in (metrics.CONTROL, metrics.CANDIDATE, metrics.INCUMBENT):
        unused = name == metrics.INCUMBENT
        arms[name] = dict(
            unused=unused,
            devices=1,
            hardware_sha256=digest(["cpu", 1]),
            model_sha256=digest("unused-placeholder") if unused else runtime["weights_sha256"],
            tokenizer_sha256=digest(_WORDS),
            runtime_sha256=digest([runtime, name]),
            incremental=name == metrics.CANDIDATE,
        )
    plan = dict(
        scope="cpu_diagnostic",
        synthetic=True,
        workload="query_rewrite",
        prompts={k: _sha(text) for k, text in prompts.items()},
        temperature=0,
        seed=0,
        ignore_eos=False,
        max_tokens=_STEPS,
        warmups=1,
        repeats=3,
        arrival_mode="fixed_batch",
        prefix_cache=False,
        add_special_tokens=False,
        apply_chat_template=False,
        arms=arms,
        batches=[],
        coverage=[],
    )
    for n in metrics.WIDTHS:
        plan["batches"].append(dict(batch=n, groups=[keys[j : j + n] for j in range(0, _MAIN, n)]))
        plan["coverage"].append(dict(batch=n, groups=[keys[_MAIN:] + keys[: n - 1]], padding=n - 1))
    return plan, prompts


def _forward(model, ids, cache=None):
    import torch

    x = torch.tensor(ids, dtype=torch.long, device="cpu")
    out = model(input_ids=x, past_key_values=cache, use_cache=True)
    logits = out.logits[:, -1]
    (layer,) = out.past_key_values.layers
    require(
        all(t.device.type == "cpu" for t in (logits, layer.keys, layer.values))
        and torch.isfinite(logits).all().item(),
        "expected finite CPU prediction with CPU KV",
    )
    kv = torch.cat((layer.keys, layer.values), dim=1)
    return logits.argmax(-1).tolist(), kv, out.past_key_values


def _reference(model, ids):
    """Independent single-row full-prefix replay, always starting without cache."""
    answer, states = [], []
    for _ in range(_STEPS):
        tokens, kv, _ = _forward(model, [ids + answer])
        states.append(kv)
        answer.extend(tokens)
    return dict(answer=answer, states=states)


def _compare(prediction, kv, expected, step):
    import torch

    require(prediction == [ref["answer"][step] for ref in expected], "greedy output drift")
    reference = torch.cat([ref["states"][step] for ref in expected])
    require(kv.shape == reference.shape, "KV shape drift")
    error = (kv - reference).abs().amax().item()
    require(error <= 1e-5, "KV drift")
    return error


def _activate(model, plan, data, references, windows, stats):
    @contextmanager
    def activate(name, spec, sample):
        require(
            plan["scope"] == "cpu_diagnostic"
            and plan["synthetic"] is True
            and name in (metrics.CONTROL, metrics.CANDIDATE)
            and spec == plan["arms"][name],
            "synthetic CPU diagnostic only",
        )
        proof = dict(
            arm_sha256=digest(spec),
            sample_sha256=sample,
            activation_sha256=digest(["cpu-only", name, sample]),
            quiescent=True,
            released=False,
            peak_bytes=None,
            prefix_cache=False,
            apply_chat_template=False,
            add_special_tokens=False,
        )

        def generate(texts, options, deadline):
            require(
                options == dict(max_tokens=_STEPS, temperature=0, seed=0, ignore_eos=False)
                and len(texts) in metrics.WIDTHS,
                "unexpected generation policy",
            )
            ids = [data[t] for t in texts]
            expected = [references[t] for t in texts]
            times, cache = [], None
            for step in range(_STEPS):
                begin = perf_counter_ns()
                require(begin < deadline, "expired CPU batch")
                tokens, kv, cache = _forward(model, ids, cache)
                error = _compare(tokens, kv, expected, step)
                stats["max_kv_abs"] = max(stats["max_kv_abs"], error)
                emit = perf_counter_ns()
                for slot, token in enumerate(tokens):
                    yield dict(index=slot, token_id=token)
                times.append((begin, emit, perf_counter_ns()))
                if spec["incremental"]:
                    ids = [[token] for token in tokens]
                else:
                    ids = [seq + [token] for seq, token in zip(ids, tokens)]
                    cache = None
            for slot, text in enumerate(texts):
                # This tiny model has no EOS. Never relabel a fixed cap as a stop.
                yield dict(
                    index=slot,
                    prompt_sha256=_sha(text),
                    input_tokens=len(data[text]),
                    finish="length",
                    empty=False,
                    cached_tokens=0,
                )
            windows.append(times)

        try:
            yield proof, generate
        finally:
            proof["released"] = True

    return activate


def _audit(group, times, answers):
    """Collector timestamps must bracket the actual generator yields, not a buffered replay."""
    previous = group["start_ns"]
    require(len(times) == _STEPS, "missing stream step")
    for begin, emit, resume in times:
        require(previous <= begin < emit <= resume, "invalid forward window")
        previous = resume
    for row in group["requests"]:
        require(
            times[0][1] <= row["first_ns"] <= times[0][2]
            and times[-1][1] <= row["last_ns"] <= times[-1][2] <= row["end_ns"],
            "buffered or mistimed stream",
        )
        require(
            (row["input_tokens"], row["answer_sha256"]) == answers[row["prompt_sha256"]]
            and row["finish"] == "length"
            and row["tokens"] == _STEPS,
            "wrong stream result",
        )


def diagnose():
    data = _samples()
    windows, stats = [], dict(max_kv_abs=0.0)
    with _model() as (model, runtime):
        plan, prompts = _plan(runtime, data)
        refs = {t: _reference(model, ids) for t, ids in data.items()}
        answers = {_sha(t): (len(data[t]), digest(ref["answer"])) for t, ref in refs.items()}
        activate = _activate(model, plan, data, refs, windows, stats)
        main = capture.capture(plan, prompts, activate)
        tail = capture.capture(plan, prompts, activate, section="coverage", main=main)
    primary = metrics.verify(plan, main)
    report = metrics.verify_coverage(plan, main, tail)
    require(
        primary["diagnostic_only"]
        and not primary["front_gate"]
        and report["combined_output_consistent"]
        and report["covered_requests"] == len(data)
        and report["diagnostic_only"]
        and not report["front_gate"]
        and not report["combined_all_nonempty_stops"],
        "unexpected CPU verdict",
    )
    groups = [
        g
        for rec in (main, tail)
        for cell in rec["batches"]
        for pair in cell["rounds"]
        for arm in pair
        for g in arm["groups"]
    ]
    require(len(groups) == len(windows), "missing stream windows")
    for group, times in zip(groups, windows):
        _audit(group, times, answers)
    widths = Counter(len(g["requests"]) for g in groups)
    slots = sum(n * count for n, count in widths.items())
    return dict(
        schema="switch-rewrite-cpu/v1",
        scope=plan["scope"],
        synthetic=True,
        runtime=runtime,
        primary_rows=_MAIN,
        supplemental_rows=len(data) - _MAIN,
        groups_by_width=dict(widths),
        generated_slots=slots,
        token_events=slots * _STEPS,
        kv_tensors_checked=2 * slots * _STEPS,
        stream_windows_checked=len(groups) * _STEPS,
        max_kv_abs=stats["max_kv_abs"],
        distinct_answers=len(set(answers.values())),
        output_consistent=report["combined_output_consistent"],
        finish="length",
        front_gate=primary["front_gate"],
        performance_evidence=False,
        service_evidence=False,
        production_corpus_used=False,
        device_requested=False,
        deployment_permitted=False,
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(diagnose(), allow_nan=False, indent=2))
