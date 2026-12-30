"""Offline CPU checks for local Qwen3 and Qwen3Next. No checkpoint code is loaded."""

import hashlib
import os
from pathlib import Path

import switch_checkpoint as checkpoint
from switch_gated_norm import SOURCE, VERSION
from switch_trial import digest, require
import switch_weight_files as files

MAX_PARAMETERS = 5_000_000
TOLERANCE = 1e-5
QWEN3 = "4b95c371fd26d40c69083dab36ac1eafd8cf82b415a0bb827275097c5ad2305b"


def _classes(family):
    import torch
    import transformers

    require(
        torch.__version__ == "2.8.0+cpu"
        and transformers.__version__ == VERSION
        and torch.get_default_dtype() == torch.float32,
        "need the reviewed CPU runtime and FP32 defaults",
    )
    if family == "qwen3":
        from transformers.models.qwen3 import modeling_qwen3 as backend

        config, model, expected = backend.Qwen3Config, backend.Qwen3ForCausalLM, QWEN3
    else:
        from transformers.models.qwen3_next import modeling_qwen3_next as backend

        require(
            all(
                getattr(backend, k) is None
                for k in (
                    "FusedRMSNormGated",
                    "causal_conv1d_fn",
                    "causal_conv1d_update",
                    "chunk_gated_delta_rule",
                    "fused_recurrent_gated_delta_rule",
                )
            ),
            "need the native CPU GDN implementation",
        )
        config, model, expected = backend.Qwen3NextConfig, backend.Qwen3NextForCausalLM, SOURCE
    raw = Path(backend.__file__).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == expected, "different local model source")
    return config, model


def _config(cls, data, arch):
    # Pass only reviewed dimensions to the installed constructor. Never forward
    # arbitrary config kwargs, dispatch directives or module references.
    fields = (
        "vocab_size hidden_size intermediate_size num_hidden_layers num_attention_heads "
        "num_key_value_heads head_dim max_position_embeddings"
    ).split()
    if arch["model_type"] == "qwen3_next":
        fields.extend(
            "linear_num_key_heads linear_num_value_heads linear_key_head_dim "
            "linear_value_head_dim linear_conv_kernel_dim num_experts num_experts_per_tok "
            "moe_intermediate_size shared_expert_intermediate_size decoder_sparse_step".split()
        )
    require(
        all(type(data.get(k)) is int and data[k] > 0 for k in fields),
        "missing CPU model dimensions",
    )
    args = {k: data[k] for k in fields}
    if "num_experts" in args:
        args["mlp_only_layers"] = data.get("mlp_only_layers", [])
    cfg = cls(**args, layer_types=arch["layer_types"], attn_implementation="eager")
    expected = dict(cfg.to_dict(), dtype="float32")
    require(
        data.keys() <= expected.keys() and digest(data) == digest({k: expected[k] for k in data}),
        "unsupported CPU config or model revision",
    )
    return cfg


def eligible(manifest):
    """Cheap metadata prefilter. Only load() can recheck actual files and CPU execution."""
    return (
        type(manifest) is dict
        and type(manifest.get("parameter_count")) is int
        and 0 < manifest["parameter_count"] <= MAX_PARAMETERS
        and manifest.get("architecture") in ("qwen3", "qwen3_next")
        and manifest.get("dtype") == "FP32"
        and manifest.get("dtypes") == ["F32"]
        and manifest.get("total_bytes") == 4 * manifest["parameter_count"]
        and type(manifest.get("shards")) is int
        and manifest["shards"] > 0
        and type(manifest.get("tensors")) is int
        and manifest["tensors"] == manifest.get("text_tensors_checked")
    )


def load(directory, manifest):
    """Recheck the intake inventory, then deserialize only the pinned local bytes."""
    require(eligible(manifest), "expected a small FP32 text checkpoint")
    require(not os.fspath(directory).startswith(("//", "\\\\")), "local checkpoint required")
    root = Path(os.path.abspath(directory))
    entries = files._inventory(root)
    require(
        sum(v[2] for v in entries.values()) <= 32 << 20,
        "invalid tiny checkpoint size",
    )
    require(digest(checkpoint.inventory(root)) == digest(manifest), "checkpoint inventory drift")
    meta, hashes = checkpoint._read(root)
    arch = checkpoint.inspect_config(root)
    require(
        arch["sha256"] == hashes["config.json"] == manifest["config_sha256"],
        "config changed during load",
    )
    config_type, model_type = _classes(arch["model_type"])
    import torch
    from safetensors.torch import load as tensors
    from switch_state_capture import weights

    cfg = _config(config_type, meta["config.json"], arch)
    state, shards = {}, []
    for name in sorted(entries.keys() - {files.INDEX}):
        with files._reader(root / name, entries[name]) as stream:
            data = stream.read(entries[name][2])
        shards.append([name, hashlib.sha256(data).hexdigest()])
        shard = tensors(data)
        require(
            state.keys().isdisjoint(shard)
            and all(
                t.device.type == "cpu" and t.dtype == torch.float32 and torch.isfinite(t).all()
                for t in shard.values()
            ),
            "duplicate, nonfinite or incompatible CPU weights",
        )
        state.update(shard)
    require(digest(shards) == manifest["shards_sha256"], "changed weight shards")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = model_type(cfg).eval()
        model.load_state_dict(state, strict=True)
    require(
        model.config._attn_implementation == "eager"
        and weights(model) == manifest["weights_sha256"]
        and sum(t.numel() for t in model.parameters()) == manifest["parameter_count"],
        "CPU model state drift",
    )
    model._pair_identity = (manifest["weights_sha256"], digest(cfg.to_dict()), arch)
    return model


def _trace(model, tokens, spec, case, keep):
    import torch
    import switch_state_capture as capture
    import switch_state_trace as trace

    cfg = model.config
    widths, scores = [], []

    def observe(module, args):
        x = args[0]
        require(x.ndim == 3 and x.shape[0] == 1 and x.shape[2] == cfg.hidden_size, "LM head shape")
        widths.append(x.shape[1])

    def call(m, ids, cache):
        options = {} if keep is None else dict(logits_to_keep=keep)
        out = m(input_ids=ids, past_key_values=cache, use_cache=True, **options)
        logits = out.logits
        require(
            logits.shape == (1, 1 if keep else ids.shape[1], cfg.vocab_size)
            and logits.dtype == torch.float32
            and torch.isfinite(logits).all(),
            "nonfinite or unexpected CPU logits",
        )
        scores.append(logits[:, -1].clone())
        return out

    handle = model.lm_head.register_forward_pre_hook(observe)
    try:
        result = capture._round(model, model.model.layers, tokens, spec, call, capture._cached)
    finally:
        handle.remove()
    rows = result["steps"]
    for i, row in enumerate(rows):
        trace._step(row, i, case, spec, rows[i - 1] if i else None)
    require(
        widths == [1 if keep else len(tokens)] + [1] * spec["decode_steps"],
        "unobserved LM head dispatch",
    )
    return rows, scores, widths


def check(model, tokens, layout, *, decode_steps=3):
    """One prefill plus greedy cached steps. Compare the native path again on exit."""
    import torch
    import switch_state_capture as capture
    import switch_state_trace as trace

    identity = getattr(model, "_pair_identity", None)
    require(identity is not None, "need a loaded pair checkpoint")
    expected, config_sha, arch = identity
    cfg = model.config
    require(
        layout == arch["layer_types"]
        and digest(cfg.to_dict()) == config_sha
        and cfg._attn_implementation == "eager"
        and not torch.is_autocast_enabled("cpu")
        and not any(m.training for m in model.modules())
        and all(p.device.type == "cpu" for p in model.parameters()),
        "different model, layer layout or runtime",
    )
    probe = capture.probe_spec(model, tokens, vocab_size=cfg.vocab_size, decode_steps=decode_steps)
    require(probe["weights_sha256"] == expected, "different loaded state")
    require(len(tokens) > 1 and max(tokens) < cfg.vocab_size, "need multiple valid prompt tokens")
    case = dict(
        model=dict(dtype="FP32", structure=arch["features"]),
        baseline=dict(max_model_len=cfg.max_position_embeddings),
        state_probe=probe,
    )
    spec = trace.freeze(case, layout)
    with torch.inference_mode(), torch.device("cpu"):
        a, full, before = _trace(model, tokens, spec, case, 0)
        b, kept, active = _trace(model, tokens, spec, case, 1)
        c, _, after = _trace(model, tokens, spec, case, None)
    deltas = [(x - y).abs().max().item() for x, y in zip(full, kept)]
    require(max(deltas) < float("inf"), "nonfinite logit delta")
    states = all(x["layers"] == y["layers"] for x, y in zip(a, b))
    greedy = all(x["token_sha256"] == y["token_sha256"] for x, y in zip(a, b))
    restored = a == c and capture.weights(model) == expected and digest(cfg.to_dict()) == config_sha
    return dict(
        passed=states and greedy and restored and max(deltas) <= TOLERANCE,
        steps=len(a),
        max_abs=max(deltas),
        logit_deltas=deltas,
        tolerance=TOLERANCE,
        native_rows=before,
        kept_rows=active,
        rollback_rows=after,
        states_equal=states,
        tokens_equal=greedy,
        restored=restored,
        weights_sha256=expected,
        native_sha256=digest(a),
        kept_sha256=digest(b),
        rollback_sha256=digest(c),
        device_requested=False,
        deployment_permitted=False,
        performance_evidence=False,
    )
