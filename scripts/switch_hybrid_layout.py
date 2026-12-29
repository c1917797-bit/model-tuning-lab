"""Stored Qwen decoder dimensions. No model import, activation or packed runtime layouts."""

from switch_trial import require


def _positive(text, key, default=None):
    value = text.get(key, default)
    require(type(value) is int and value > 0, "invalid " + key)
    return value


def check_storage(config, text, arch):
    """Reject unsupported layouts before scanning the payload or resolving an ambiguous wrapper."""
    family = arch["model_type"]
    require(
        family in ("qwen3", "qwen3_next", "qwen3_5", "qwen3_5_text")
        and "quantization" not in arch["nodes"]
        and bool(arch["features"]["num_experts"]) == (family == "qwen3_next"),
        "need a reviewed quantized or expert layout",
    )
    for src in (config, text):
        require(
            all(src.get(k) is None for k in ("quantize_config", "compression_config"))
            and not any(
                src.get(k)
                for k in (
                    "load_in_4bit",
                    "load_in_8bit",
                    "quant_method",
                    "num_local_experts",
                    "n_routed_experts",
                )
            ),
            "unsupported compressed or expert storage",
        )
    if config is not text:
        defaults = {
            "num_experts": 0,
            "attn_output_gate": family != "qwen3",
            "attention_bias": False,
            "tie_word_embeddings": False,
        }
        keys = set(defaults) | {
            "hidden_size",
            "num_hidden_layers",
            "intermediate_size",
            "layer_types",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
        }
        keys.update(k for k in config if k.startswith("linear_"))
        for key in sorted(keys.intersection(config)):
            root = config[key]
            nested = text.get(key, defaults.get(key))
            require(
                type(root) is type(nested) and root == nested, "conflicting wrapper field " + key
            )


def _gdn(check, prefix, text, fused):
    hidden = text["hidden_size"]
    key_heads = text["linear_num_key_heads"]
    value_heads = text["linear_num_value_heads"]
    require(value_heads % key_heads == 0, "inconsistent GDN key/value heads")
    key = key_heads * text["linear_key_head_dim"]
    value = value_heads * text["linear_value_head_dim"]
    channels = 2 * key + value
    if fused:
        check(prefix + "in_proj_qkvz.weight", [channels + value, hidden])
        check(prefix + "in_proj_ba.weight", [2 * value_heads, hidden])
    else:
        check(prefix + "in_proj_qkv.weight", [channels, hidden])
        check(prefix + "in_proj_z.weight", [value, hidden])
        for role in ("a", "b"):
            check(prefix + "in_proj_" + role + ".weight", [value_heads, hidden])
    check(prefix + "conv1d.weight", [channels, 1, text["linear_conv_kernel_dim"]])
    check(prefix + "norm.weight", [text["linear_value_head_dim"]])
    check(prefix + "out_proj.weight", [hidden, value])
    # Both are direct nn.Parameters, not Linear weights. FP32 storage is also
    # supported for these two time/decay parameters of reduced precision models.
    for role in ("dt_bias", "A_log"):
        check(prefix + role, [value_heads], allow_fp32=True)


def _full(check, prefix, text, gated):
    heads = text["num_attention_heads"]
    hidden = text["hidden_size"]
    head = _positive(text, "head_dim", hidden // heads)
    bias = text.get("attention_bias", False)
    require(
        type(bias) is bool and ("head_dim" in text or not hidden % heads), "unsupported head layout"
    )
    q = heads * head
    kv = text["num_key_value_heads"] * head
    for role, rows, cols in (
        ("q", q * (1 + int(gated)), hidden),
        ("k", kv, hidden),
        ("v", kv, hidden),
        ("o", hidden, q),
    ):
        base = prefix + role + "_proj"
        check(base + ".weight", [rows, cols])
        if bias:
            check(base + ".bias", [rows])
    for role in ("q", "k"):
        check(prefix + role + "_norm.weight", [head])


def _mlp(check, prefix, hidden, width):
    for name in ("gate_proj", "up_proj"):
        check(prefix + name + ".weight", [width, hidden])
    check(prefix + "down_proj.weight", [hidden, width])


def check_layers(check, prefix, text, arch):
    """Apply the Transformers 4.57.6 Qwen3Next or dense Qwen storage contract."""
    family = arch["model_type"]
    is_next = family == "qwen3_next"
    hidden = text["hidden_size"]
    width = _positive(text, "intermediate_size")
    # Qwen3NextAttention always projects both query and output gate, without
    # an attn_output_gate entry in the serialized Transformers configuration.
    gated = text.get("attn_output_gate", family != "qwen3")
    require(type(gated) is bool and (not is_next or gated), "unsupported attention output gate")
    kinds = arch["layer_types"]
    if is_next:
        step = _positive(text, "decoder_sparse_step", 1)
        dense = text.get("mlp_only_layers", [])
        require(
            isinstance(dense, list)
            and all(type(i) is int and 0 <= i < len(kinds) for i in dense)
            and len(dense) == len(set(dense)),
            "invalid mlp_only_layers",
        )
        dense = set(dense)
        experts = arch["features"]["num_experts"]
        routed = _positive(text, "moe_intermediate_size")
        shared = _positive(text, "shared_expert_intermediate_size")

    for i, kind in enumerate(kinds):
        layer = prefix + f"layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            check(layer + norm + ".weight", [hidden])
        if kind == "full_attention":
            _full(check, layer + "self_attn.", text, gated)
        else:
            _gdn(check, layer + "linear_attn.", text, is_next)
        ff = layer + "mlp."
        if is_next and i not in dense and (i + 1) % step == 0:
            check(ff + "gate.weight", [experts, hidden])
            check(ff + "shared_expert_gate.weight", [1, hidden])
            _mlp(check, ff + "shared_expert.", hidden, shared)
            for expert in range(experts):
                _mlp(check, ff + f"experts.{expert}.", hidden, routed)
        else:
            _mlp(check, ff, hidden, width)
