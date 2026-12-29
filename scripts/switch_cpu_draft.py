"""Check greedy draft/verify and KV rollback on two tiny, local, seeded CPU Qwen3s."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

from switch_trial import digest, require, script_id


_OFFLINE = dict(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TORCH_DEVICE_BACKEND_AUTOLOAD="0",
    HF_HUB_DISABLE_TELEMETRY="1",
    USE_TF="0",
    USE_FLAX="0",
    CUDA_VISIBLE_DEVICES="",
)
_PROMPT = [7, 10, 3, 14, 6]
_SEED = 719
_STEPS = 3


@contextmanager
def _models():
    """Construct the shallower drafter by dropping the last target block, without training."""
    previous = {k: os.environ.get(k) for k in _OFFLINE}
    os.environ.update(_OFFLINE)
    try:
        import torch

        require(torch.__version__ == "2.8.0+cpu", "requires the local PyTorch 2.8.0 CPU build")
        state, threads = torch.get_rng_state(), torch.get_num_threads()
        try:
            import transformers
            from transformers.models.qwen3 import modeling_qwen3 as hf
            from switch_state_capture import weights

            require(transformers.__version__ == "4.57.6", "requires local Transformers 4.57.6")
            torch.set_num_threads(1)
            torch.default_generator.manual_seed(_SEED)
            with torch.device("cpu"), torch.inference_mode():
                config = dict(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    max_position_embeddings=128,
                    attn_implementation="eager",
                    use_cache=True,
                )
                target, draft = [
                    hf.Qwen3ForCausalLM(hf.Qwen3Config(**config, num_hidden_layers=n)).eval()
                    for n in (3, 2)
                ]
                source = target.state_dict()
                draft.load_state_dict({k: source[k] for k in draft.state_dict()}, strict=True)
                require(
                    all(
                        p.device.type == "cpu" and p.dtype == torch.float32
                        for m in (target, draft)
                        for p in m.parameters()
                    ),
                    "CPU FP32 only",
                )
                runtime = dict(
                    seed=_SEED,
                    device="cpu",
                    dtype="float32",
                    threads=torch.get_num_threads(),
                    torch=str(torch.__version__),
                    transformers=transformers.__version__,
                    hf_sha256=hashlib.sha256(Path(hf.__file__).read_bytes()).hexdigest(),
                    script_sha256=script_id("switch_cpu_draft.py"),
                    validator_sha256=script_id("switch_draft_trace.py"),
                    accounting_sha256=script_id("switch_speculation.py"),
                    target_weights_sha256=weights(target),
                    draft_weights_sha256=weights(draft),
                    config=config,
                    target_layers=3,
                    draft_layers=2,
                )
                yield target, draft, runtime
        finally:
            torch.set_rng_state(state)
            torch.set_num_threads(threads)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _forward(model, ids, cache=None):
    import torch

    x = torch.tensor([ids], dtype=torch.long, device="cpu")
    out = model(input_ids=x, past_key_values=cache, use_cache=True)
    require(torch.isfinite(out.logits).all().item(), "nonfinite CPU logits")
    return out.logits[0].argmax(dim=-1).tolist(), out.past_key_values


def _state(cache):
    return tuple(t for layer in cache.layers for t in (layer.keys, layer.values))


def _compare(actual, cache):
    import torch

    expected = _state(cache)
    require(len(actual) == len(expected) > 0, "missing layer KV")
    worst = 0.0
    for got, ref in zip(actual, expected):
        require(
            got.shape == ref.shape
            and torch.isfinite(got).all().item()
            and torch.allclose(got, ref, rtol=0, atol=1e-5),
            "KV differs from independent recomputation",
        )
        worst = max(worst, (got - ref).abs().max().item())
    return worst


def _request(length, target, draft=None):
    """The most recently emitted correction or bonus becomes the next input."""
    prediction, cache = _forward(target, _PROMPT)
    if draft is not None:
        _, small = _forward(draft, _PROMPT)
    answer = [prediction[-1]]
    request = dict(
        id="request0",
        prompt_sha256=digest(_PROMPT),
        input_tokens=len(_PROMPT),
        first_token=answer[0],
        first_ns=perf_counter_ns(),
        finish="stop",
    )
    if draft is None:
        request["steps"] = []
        while len(answer) < length:
            prediction, cache = _forward(target, answer[-1:], cache)
            answer.append(prediction[-1])
            request["steps"].append(dict(token=answer[-1], end_ns=perf_counter_ns()))
        return request, answer, []

    request["rounds"], states = [], []
    while len(answer) < length:
        remaining = length - len(answer)
        prefix = len(_PROMPT) + len(answer)
        proposal = []
        token = answer[-1]
        for _ in range(_STEPS):
            prediction, small = _forward(draft, [token], small)
            token = prediction[-1]
            proposal.append(token)
        # Materialize all proposed KV, even the final position, on both sides.
        _, small = _forward(draft, [token], small)
        draft_end = perf_counter_ns()
        prediction, cache = _forward(target, [answer[-1], *proposal], cache)
        verified = prediction[:remaining]
        accepted = 0
        for guess, truth in zip(proposal, verified):
            if guess != truth:
                break
            accepted += 1
        emitted = verified[: accepted + 1]
        for kv in (cache, small):
            require(kv.get_seq_length() == prefix + len(proposal), "wrong proposal cache length")
            kv.crop(prefix + accepted)
        answer.extend(emitted)
        # Charge the tiny diagnostic snapshots to verification, not the next proposal.
        states.append(tuple(tuple(t.clone() for t in _state(c)) for c in (cache, small)))
        request["rounds"].append(
            dict(
                draft=proposal,
                verified=verified,
                accepted=accepted,
                emitted=emitted,
                rollback=len(proposal) - accepted,
                draft_end_ns=draft_end,
                end_ns=perf_counter_ns(),
            )
        )
    return request, answer, states


def _recompute(target, draft, answer, rounds, states):
    """Fresh, full-prefix passes, outside both timed arms, without using either live cache."""
    native, _ = _forward(target, _PROMPT + answer)
    require(native[len(_PROMPT) - 1 : -1] == answer, "native greedy replay mismatch")
    require(len(rounds) == len(states), "incomplete round state")
    prefix = _PROMPT + answer[:1]
    worst = 0.0
    for row, pair in zip(rounds, states):
        require(len(pair) == 2, "missing target or draft state")
        start = len(prefix) - 1
        proposed, verified = row["draft"], row["verified"]
        for model, saved, tokens in zip((target, draft), pair, (verified, proposed)):
            replay, _ = _forward(model, prefix + proposed)
            require(replay[start : start + len(tokens)] == tokens, "proposal or verification drift")
            # Committed KV excludes any correction/bonus not yet passed to the model.
            _, reference = _forward(model, prefix + proposed[: row["accepted"]])
            worst = max(worst, _compare(saved, reference))
        prefix.extend(row["emitted"])
        require(prefix == (_PROMPT + answer)[: len(prefix)], "committed prefix differs from native")
    require(prefix == _PROMPT + answer, "incomplete greedy output")
    return worst


def _decision(row):
    """Distinguish a real mismatch from unused tail proposals."""
    accepted = row["accepted"]
    if accepted < min(len(row["draft"]), len(row["verified"])):
        return "correction"
    return "bonus" if len(row["emitted"]) > accepted else "limit"


def _diagnose(target, draft, runtime, length):
    from switch_draft_trace import summarize_run
    from switch_speculation import _run

    native, answer, _ = _request(length, target)
    treatment, candidate, states = _request(length, target, draft)
    require(answer == candidate, "draft result differs from native greedy")
    rounds = treatment["rounds"]
    error = _recompute(target, draft, answer, rounds, states)
    settings = dict(
        mtp=_STEPS,
        tp=1,
        pp=1,
        dp=1,
        batch=1,
        concurrency=1,
        gdn=0,
        graph=0,
        prefix_cache=0,
        max_model_len=64,
        max_num_seqs=1,
        max_num_batched_tokens=64,
        prefill_chunk=64,
    )
    pin = digest(runtime)
    raw = {
        tag: dict(
            sample_sha256=digest([pin, tag, req]),
            runtime_sha256=pin,
            settings=dict(settings, mtp=width),
            requests=[req],
        )
        for tag, req, width in (("native", native, 0), ("treatment", treatment, _STEPS))
    }
    ref = dict(id=native["id"], prompt_sha256=digest(_PROMPT), answer_sha256=digest(answer))
    run = summarize_run(
        raw,
        settings=settings,
        runtime_sha256=pin,
        reference=[ref],
        input_tokens=len(_PROMPT),
        output_tokens=length,
        output_mode="exact",
        vocab_size=target.config.vocab_size,
    )
    metrics = _run(run, _STEPS, 1, length - 1, True)
    require(
        metrics["tokens"] == length - 1 and metrics["rounds"] == len(rounds),
        "incomplete raw validation",
    )
    return dict(
        output_tokens=length,
        decode_tokens=metrics["tokens"],
        answer_sha256=digest(answer),
        output_matches=True,
        max_kv_abs=error,
        kv_tensors_checked=sum(len(tensors) for pair in states for tensors in pair),
        rounds=[
            dict(
                decision=_decision(r),
                accepted=r["accepted"],
                emitted=len(r["emitted"]),
                rollback=r["rollback"],
                verified=len(r["verified"]),
            )
            for r in rounds
        ],
        timing_diagnostic_only=run,
    )


def diagnose():
    with _models() as (target, draft, runtime):
        cases = [_diagnose(target, draft, runtime, length) for length in (10, 2)]
    require(
        {r["accepted"] for r in cases[0]["rounds"]} >= {0, 1, _STEPS}
        and {r["decision"] for r in cases[0]["rounds"]} == {"limit", "correction", "bonus"}
        and cases[1]["rounds"][0]["verified"] == 1
        and cases[1]["rounds"][0]["decision"] == "limit",
        "missing rollback or short-tail coverage",
    )
    return dict(
        schema="switch-cpu-draft/v1",
        scope="offline",
        model="tiny-random-qwen3",
        runtime=runtime,
        runtime_sha256=digest(runtime),
        prompt_sha256=digest(_PROMPT),
        input_tokens=len(_PROMPT),
        draft_width=_STEPS,
        cases=cases,
        checkpoint_validated=False,
        production_mtp_validated=False,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(diagnose(), allow_nan=False, indent=2))
