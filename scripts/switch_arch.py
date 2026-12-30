"""Read local HF metadata for ascend-architecture-fit. No model code is imported.

Run with a checkpoint directory or config.json to obtain its digest and nodes.
With SOURCE TARGET CATALOG.json, return a reviewed exact-cover problem. The
catalog is scoped to the pair of file digests and contains reviewed=true,
evidence (review reference), cost_unit="hours", options mapping implementation
IDs to {covers: [nodes], mode: reuse|adapt|new, cost: hours}, and interactions
as [left_id, right_id, hours_or_null] triples. Null means incompatible.
This models component boundaries, not a traced forward graph or a device lease.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


_TEXT = {
    "qwen3": "qwen3", "qwen3_moe": "qwen3_moe", "qwen3_next": "qwen3_next",
    "qwen3_5": "qwen3_5_text", "qwen3_5_moe": "qwen3_5_moe_text",
    "qwen3_5_text": "qwen3_5_text", "qwen3_5_moe_text": "qwen3_5_moe_text",
}
_GDN_DIMS = ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
             "linear_value_head_dim", "linear_conv_kernel_dim")
_FULL_DIMS = ("num_attention_heads", "num_key_value_heads", "head_dim")


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _number(cfg, name, default=None, minimum=1):
    value = cfg.get(name, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"missing or invalid {name}")
    return value


def _component_config(cfg):
    # A moved checkpoint may serialize a new location. Keep every other field.
    return {k: v for k, v in cfg.items()
            if not (k == "_name_or_path" and isinstance(v, str))}


def _mtp_depth(root, text):
    # An omitted declaration supplies no vote. Explicit zero means disabled.
    depths = {_number(cfg, key, minimum=0) for cfg in (root, text)
              for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers") if key in cfg}
    if len(depths) > 1:
        raise ValueError("conflicting mtp layer counts")
    depth = next(iter(depths), 0)
    if depth and root is not text:
        for key in sorted(root.keys() & text.keys()):
            sharing = key in ("tie_word_embeddings", "share_embedding_and_output_weights",
                              "share_embeddings_and_output_weights", "shared_head")
            if (sharing or key.startswith("mtp_")) and _digest(root[key]) != _digest(text[key]):
                raise ValueError(f"conflicting mtp setting {key}")
    return depth


def _check_vision(root, text, towers):
    # Check only explicit declarations. An empty tower is still unverified.
    if len({_digest(cfg) for cfg in towers}) > 1:
        raise ValueError("conflicting vision_config declarations")
    for key in ("image_token_id", "video_token_id", "vision_token_id",
                "vision_start_token_id", "vision_end_token_id"):
        ids = {_number(cfg, key, minimum=0) for cfg in (root, text, *towers)
               if cfg.get(key) is not None}
        if len(ids) > 1:
            raise ValueError(f"conflicting vision setting {key}")


def inspect_config(path):
    """Return a path-free inventory. The digest identifies config bytes only."""
    file = Path(path)
    if file.is_dir():
        file = file / "config.json"
    if not file.is_file() or file.stat().st_size > 4 * 1024**2:
        raise ValueError("missing or oversized HF config")
    raw = file.read_bytes()
    root = json.loads(raw.decode("utf-8-sig"))
    if (not isinstance(root, dict) or not isinstance(root.get("model_type"), str)
            or root["model_type"] not in _TEXT):
        raise ValueError("unreviewed model_type")
    family = root["model_type"]
    text = root.get("text_config", root)
    if not isinstance(text, dict) or text.get("model_type") != _TEXT[family]:
        raise ValueError("unreviewed or inconsistent text_config")
    dims = {k: _number(text, k) for k in (
        "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads"
    )}
    layers = dims["num_hidden_layers"]
    if dims["num_attention_heads"] % dims["num_key_value_heads"]:
        raise ValueError("inconsistent attention heads")
    if "head_dim" in text:
        dims["head_dim"] = _number(text, "head_dim")
    hybrid = family not in {"qwen3", "qwen3_moe"}
    layout = text.get("layer_types")
    if layout is None and not hybrid and not text.get("use_sliding_window"):
        if layers > 4096:
            raise ValueError("invalid layer count")
        layout = ["full_attention"] * layers
    if (not isinstance(layout, list) or len(layout) != layers or
            any(layer not in ("linear_attention", "full_attention") for layer in layout) or
            ("linear_attention" in layout) != hybrid):
        raise ValueError("missing or unknown attention layout")

    nodes = ["model", "attention", "cache", "ffn", "graph"]
    if hybrid:
        nodes.append("linear_attention")
        for key in _GDN_DIMS:
            dims[key] = _number(text, key)
        if dims["linear_num_value_heads"] % dims["linear_num_key_heads"]:
            raise ValueError("inconsistent GDN key/value heads")
    experts = _number(text, "num_experts", 0, 0)
    if bool(experts) != ("moe" in family or family == "qwen3_next"):
        raise ValueError("missing or inconsistent expert layout")
    if experts:
        if _number(text, "num_experts_per_tok") > experts:
            raise ValueError("invalid MoE routing")
    mtp = _mtp_depth(root, text)
    if mtp:
        nodes.append("mtp")
    for node in ("quantization", "vision"):
        key = node + "_config"
        metadata = [cfg[key] for cfg in (root, text) if cfg.get(key) is not None]
        if any(not isinstance(value, dict) for value in metadata):
            raise ValueError(f"invalid {key}")
        if metadata:
            if node == "vision":
                _check_vision(root, text, metadata)
            nodes.append(node)
    features = dict(dims, num_experts=experts, mtp_layers=mtp,
                    linear_layers=layout.count("linear_attention"),
                    full_layers=layout.count("full_attention"))
    # The catalog is still tied to the raw bytes of both files. Only component
    # signatures may ignore relocation.
    semantic = _component_config(root)
    if "text_config" in root:
        semantic["text_config"] = _component_config(text)
    common = [family, dims["hidden_size"], root.get("dtype"), root.get("torch_dtype"),
              text.get("dtype"), text.get("torch_dtype"),
              root.get("quantization_config"), text.get("quantization_config")]

    def fields(prefixes, keys=(), *, contains=(), omit=()):
        # A wrapper and its text_config may both specify the same setting.
        # Never choose a framework-dependent precedence during offline review.
        def select(cfg):
            return {k: v for k, v in cfg.items() if k not in omit and
                    (k.startswith(prefixes) or k in keys or any(term in k for term in contains))}
        return [select(text), select(root) if root is not text else {}]

    # Only the reviewed projection dimensions are branch-local. Preserve
    # unknown head/linear settings and explicit wrapper declarations for review.
    shared = [layout, fields(
        ("head_", "rope_", "attention_", "linear_"),
        ("hidden_size", "num_hidden_layers", "layer_types", "full_attention_interval", "rms_norm_eps"),
        omit=_GDN_DIMS + _FULL_DIMS,
    )]
    attention = [shared, fields(
        ("attn_", "output_gate_", "rotary_"),
        _FULL_DIMS + ("partial_rotary_factor", "sliding_window", "use_sliding_window", "max_window_layers"),
    )]
    linear = [shared, fields(
        ("mamba_", "ssm_", "gdn_", "recurrent_"), _GDN_DIMS + ("hidden_act",),
    )]
    # KV and recurrent state are handed between steps. A new interpretation
    # of either one also invalidates a reused cache or speculative path.
    cache = [attention, linear if hybrid else None, fields(
        ("cache_", "kv_cache_"), ("max_position_embeddings", "use_cache"),
    )]
    ffn = fields(
        ("mlp_", "hidden_act", "moe_", "router_"),
        ("hidden_size", "decoder_sparse_step", "norm_topk_prob"),
        contains=("expert", "intermediate"),
    )
    # Draft layers consume the decoder FFN and can share input and output weights.
    # Keep wrapper-level declarations even when absent from the text config.
    mtp_settings = fields(
        ("mtp_", "nextn_", "share_", "shared_", "tie_", "lm_head_", "embed_", "embedding_"),
        ("num_nextn_predict_layers", "vocab_size", "hidden_act", "intermediate_size",
         "num_shared_layers", "num_shared_experts", "num_experts_per_tok"),
    )
    # The input mapping and projector can live outside either vision_config.
    vision = fields(
        ("vision_", "visual_", "image_", "video_", "pixel_", "mm_", "multimodal_",
         "multi_modal_", "projector_", "deepstack_", "processor_", "preprocessor_"),
        ("patch_size", "spatial_merge_size", "merge_size", "temporal_patch_size",
         "in_channels", "num_channels", "tokens_per_second", "second_per_grid_ts",
         "language_model_only"),
    )
    parts = {
        "model": semantic, "graph": semantic, "attention": attention, "linear_attention": linear,
        "cache": cache,
        "ffn": ffn,
        "mtp": [mtp, cache, ffn, mtp_settings],
        "vision": vision,
        "quantization": common,
    }
    return dict(sha256=hashlib.sha256(raw).hexdigest(), model_type=family, features=features,
                layer_types=layout,
                nodes=nodes, signatures={k: _digest([common, parts[k]]) for k in nodes},
                scope="config_only")


def _cost(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("cost must be finite non-negative hours")
    return value


def build_architecture(source, target, catalog):
    """Filter reviewed candidates, including changed dependencies, before cover()."""
    src, dst = inspect_config(source), inspect_config(target)
    if (not isinstance(catalog, dict) or catalog.get("source_sha256") != src["sha256"] or
            catalog.get("target_sha256") != dst["sha256"] or
            catalog.get("reviewed") is not True or catalog.get("cost_unit") != "hours" or
            not isinstance(catalog.get("evidence"), str) or not catalog["evidence"].strip()):
        raise ValueError("unreviewed catalog or config digest mismatch")
    changed = [n for n in dst["nodes"] if src["signatures"].get(n) != dst["signatures"][n]]
    accepted, excluded, intervention = {}, {}, {}
    options = catalog.get("options")
    if not isinstance(options, dict) or not options:
        raise ValueError("no implementation catalog")
    for name, item in options.items():
        if not isinstance(name, str) or not isinstance(item, dict):
            raise ValueError("invalid candidate implementation")
        covers, mode = item.get("covers"), item.get("mode")
        if (not name.strip() or not isinstance(covers, list) or not covers or
                not all(isinstance(node, str) for node in covers) or
                len(set(covers)) != len(covers) or not set(covers) <= set(dst["nodes"]) or
                mode not in ("reuse", "adapt", "new")):
            raise ValueError("invalid candidate implementation")
        cost = _cost(item.get("cost"))
        changes = sorted(set(covers).intersection(changed))
        if mode == "reuse" and changes:
            excluded[name] = changes
        else:
            accepted[name] = [covers, cost]
            # Only break ties between equally priced, already reviewed covers.
            if mode == "reuse":
                intervention[name] = 0
            elif mode == "adapt":
                intervention[name] = 1 if item.get("kind") == "configuration" else 2
            else:
                intervention[name] = 4 if item.get("kind") == "operator" else 3
    missing = set(dst["nodes"]) - {node for covers, _ in accepted.values() for node in covers}
    if missing:
        raise ValueError(f"require reviewed implementations for {sorted(missing)}")
    interactions, pairs = [], set()
    if not isinstance(catalog.get("interactions"), list):
        raise ValueError("explicit interactions list required")
    for interaction in catalog["interactions"]:
        if (not isinstance(interaction, list) or len(interaction) != 3 or
                not all(isinstance(name, str) for name in interaction[:2])):
            raise ValueError("invalid interaction")
        left, right, cost = interaction
        pair = frozenset((left, right))
        if len(pair) != 2 or not pair <= options.keys() or pair in pairs:
            raise ValueError("invalid or duplicate candidate pair")
        pairs.add(pair)
        if cost is not None:
            _cost(cost)
        if pair <= accepted.keys():
            interactions.append([left, right, cost])
    # JSON object order has no meaning in the approved catalog digest. Keep
    # MILP columns and the selected cover stable across serialization too.
    accepted = dict(sorted(accepted.items()))
    return dict(source=src, target=dst, changed=changed, excluded=excluded,
                removed=sorted(set(src["nodes"]) - set(dst["nodes"])),
                graph=dict(nodes=dst["nodes"], options=accepted, interactions=interactions,
                           intervention={k: intervention[k] for k in accepted}),
                evidence=catalog["evidence"], cost_unit="hours", catalog_sha256=_digest(catalog))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target", nargs="?")
    parser.add_argument("catalog", nargs="?", type=Path)
    args = parser.parse_args()
    if bool(args.target) != bool(args.catalog):
        parser.error("provide both target and catalog, or neither")
    if args.catalog:
        report = build_architecture(args.source, args.target,
                                    json.loads(args.catalog.read_text(encoding="utf-8-sig")))
    else:
        report = inspect_config(args.source)
    print(json.dumps(report, indent=2, allow_nan=False))
