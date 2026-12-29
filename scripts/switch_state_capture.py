"""Paired CPU-only capture on an already loaded, trusted PyTorch causal LM.

The host owns the model and both calls. No paths are imported, no remote code
is resolved, no service is contacted and no model parameter is modified.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import secrets

import torch

from switch_adaptation import _load, preflight, prepare
import switch_state_trace as contract
from switch_trial import digest, require, script_id
from validate_monkeypatch_package import digest as sha


def _bytes(value):
    require(
        isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and value.numel() > 0,
        "need a nonempty dense CPU tensor",
    )
    return memoryview(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy())


def fingerprint(value):
    raw = _bytes(value)
    dtype = {torch.float32: "FP32", torch.float16: "FP16", torch.bfloat16: "BF16"}.get(value.dtype)
    require(dtype and torch.isfinite(value).all().item(), "unsupported or nonfinite activation")
    return dict(shape=list(value.shape), dtype=dtype, sha256=hashlib.sha256(raw).hexdigest())


def weights(model):
    """Stream actual parameter and persistent buffer bytes without serializing an entire checkpoint."""
    state = model.state_dict()
    require(bool(state), "model has no weights")
    return digest(
        [
            [name, list(t.shape), str(t.dtype), hashlib.sha256(_bytes(t)).hexdigest()]
            for name, t in sorted(state.items())
        ]
    )


def _prompt(tokens):
    require(
        isinstance(tokens, list)
        and 1 <= len(tokens) <= 512
        and all(type(t) is int and t >= 0 for t in tokens),
        "expected a short list of token ids",
    )
    return digest(tokens)


def probe_spec(model, tokens, *, vocab_size, decode_steps=3, repeats=3):
    return dict(
        input_sha256=_prompt(tokens),
        prompt_tokens=len(tokens),
        weights_sha256=weights(model),
        vocab_size=vocab_size,
        decode_steps=decode_steps,
        repeats=repeats,
    )


def _cached(cache, i, kind):
    """Collect valid logical state only. Unknown or paged physical layouts need a trusted reader."""
    if hasattr(cache, "layers"):
        layer = cache.layers[i]
        if kind == "full_attention":
            return dict(key=layer.keys, value=layer.values)
        return dict(conv=layer.conv_states, recurrent=layer.recurrent_states)
    if kind == "linear_attention":
        return dict(conv=cache.conv_states[i], recurrent=cache.recurrent_states[i])
    if hasattr(cache, "key_cache"):
        return dict(key=cache.key_cache[i], value=cache.value_cache[i])
    k, v = cache[i]
    return dict(key=k, value=v)


def _cache(cache, layout, reader):
    require(cache is not None, "missing model cache")
    return [
        {k: fingerprint(v) for k, v in reader(cache, i, kind).items()}
        for i, kind in enumerate(layout)
    ]


def _round(model, modules, tokens, spec, call, reader):
    cache = None
    steps = []
    ids = torch.tensor([tokens], dtype=torch.long, device="cpu")
    captured = []

    def record(index):
        def observe(module, args, output):
            require(index == len(captured), "missing, duplicate or reordered decoder layer")
            h = output[0] if isinstance(output, tuple) else output
            captured.append(fingerprint(h))

        return observe

    handles = []
    try:
        for i, module in enumerate(modules):
            handles.append(module.register_forward_hook(record(i)))
        for i in range(1 + spec["decode_steps"]):
            before = (
                None
                if i == 0
                else contract.cache_digest(_cache(cache, spec["layer_types"], reader))
            )
            input_id = digest(ids[0].tolist())
            captured.clear()
            out = call(model, ids, cache)
            require(input_id == digest(ids[0].tolist()), "model overwrote tokens")
            require(len(captured) == len(modules), "missed decoder layers")
            cache = out.past_key_values
            layers = _cache(cache, spec["layer_types"], reader)
            for layer, hidden in zip(layers, captured):
                require("hidden" not in layer, "cache reader must not supply hidden states")
                layer["hidden"] = hidden
            scores = out.logits[:, -1, :]
            logits = fingerprint(scores)
            ids = scores.argmax(-1, keepdim=True)
            steps.append(
                dict(
                    input_sha256=input_id,
                    cache_before_sha256=before,
                    token_sha256=digest(ids[0].tolist()),
                    logits=logits,
                    layers=layers,
                )
            )
    finally:
        for h in handles:
            h.remove()
    return dict(run_id=secrets.token_hex(32), steps=steps)


def _save(root, name, obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(len(data.encode()) <= 16 * 1024**2, "oversized state artifact")
    with (root / name).open("x", encoding="utf-8") as f:
        f.write(data)


def capture(
    folder,
    case,
    work,
    model,
    tokens,
    *,
    native,
    adapted,
    runtime_sha256,
    author,
    modules=None,
    reader=_cached,
):
    """Capture a bounded, single-stream greedy probe. Write no review or approval."""
    root = Path(folder).resolve()
    for name in (
        "native.json",
        "adapted.json",
        "native.trace.json",
        "adapted.trace.json",
        "result.json",
        "review.json",
        "first-difference.json",
    ):
        require(not (root / name).exists(), "use a fresh capture directory")
    bindings = _load(root, "bindings.json")
    preflight(root, work, case, bindings)
    spec = work["state_probe"]
    require(
        spec == contract.freeze(case, spec["layer_types"])
        and work["case_sha256"] == digest(case)
        and work["resumable"]
        and spec["input_sha256"] == _prompt(tokens)
        and spec["prompt_tokens"] == len(tokens)
        and max(tokens) < spec["vocab_size"],
        "unbound probe input",
    )
    require(
        all(not m.training for m in model.modules()) and native is not adapted,
        "need two distinct paths on an eval model",
    )
    sha(runtime_sha256, "runtime")
    modules = list(model.model.layers if modules is None else modules)
    require(
        len(modules) == work["layers"] == len({id(m) for m in modules})
        and set(modules) <= set(model.modules()),
        "invalid decoder modules",
    )
    require(weights(model) == spec["weights_sha256"], "model parameter drift before capture")
    binding = digest([bindings["active"], bindings["checks"]])
    seen = set()
    traces = []
    producer = script_id("switch_state_capture.py")
    with torch.inference_mode():
        for arm, call in (("native", native), ("adapted", adapted)):
            trace = dict(
                schema="switch-state-trace/v1",
                scope="offline",
                arm=arm,
                producer_sha256=producer,
                runtime_sha256=runtime_sha256,
                request_sha256=digest(work),
                weights_sha256=spec["weights_sha256"],
                input_sha256=spec["input_sha256"],
                runs=[],
            )
            if arm == "adapted":
                trace["binding_sha256"] = binding
            for _ in range(spec["repeats"]):
                trace["runs"].append(_round(model, modules, tokens, spec, call, reader))
            _save(root, arm + ".trace.json", trace)
            require(weights(model) == spec["weights_sha256"], "model parameter drift after " + arm)
            summary = contract.summarize(trace, work, case, arm, binding, seen)
            _save(root, arm + ".json", summary)
            traces.append(trace)
    change = contract.difference(*(t["runs"][0]["steps"] for t in traces))
    if change:
        _save(
            root,
            "first-difference.json",
            dict(
                **change,
                scope="offline",
                request_sha256=digest(work),
                traces=[digest(t) for t in traces],
            ),
        )
        raise ValueError(f"first adapted state mismatch {change}")
    return prepare(root, work, case, author)
