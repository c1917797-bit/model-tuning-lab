"""Metadata-only Qwen3.5-family 27B layout preflight. Never open weight shards."""

import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat

import switch_auxiliary as auxiliary
import switch_checkpoint as checkpoint
import switch_hybrid_layout as hybrid
import switch_space
import switch_weight_files as files
from switch_trial import digest, require

TEXT = dict(
    model_type="qwen3_5_text",
    dtype="bfloat16",
    mamba_ssm_dtype="float32",
    hidden_size=5120,
    intermediate_size=17408,
    num_hidden_layers=64,
    num_attention_heads=24,
    num_key_value_heads=4,
    head_dim=256,
    attention_bias=False,
    attn_output_gate=True,
    full_attention_interval=4,
    linear_num_key_heads=16,
    linear_num_value_heads=48,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    vocab_size=248320,
    tie_word_embeddings=False,
    max_position_embeddings=262144,
    mtp_num_hidden_layers=1,
    mtp_use_dedicated_embeddings=False,
    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 16,
)
VISION = dict(
    depth=27,
    hidden_size=1152,
    intermediate_size=4304,
    out_hidden_size=5120,
    num_heads=16,
    num_position_embeddings=2304,
    in_channels=3,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
    deepstack_visual_indexes=[],
)
PREFIXES = {"text": ("model.language_model.", "model."), **auxiliary.PREFIXES}


def _read(path, cap, *, index=False):
    identity = files._identity(path.lstat())
    require(0 < identity[2] <= cap, "unexpected metadata size")
    with files._reader(path, identity) as stream:
        raw = stream.read(identity[2])
    require(len(raw) == identity[2], "short metadata")
    if index:
        data = files._index_object(raw)
    else:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=checkpoint._unique)
        require(type(data) is dict, "need a JSON object")
        digest(data)  # Reject non-finite numbers even in unused metadata.
    return data, hashlib.sha256(raw).hexdigest()


def _shapes(cfg, arch):
    text = cfg["text_config"]
    hybrid.check_storage(cfg, text, arch)
    require(
        arch["model_type"] == "qwen3_5"
        and cfg.get("language_model_only") is False
        and cfg.get("tie_word_embeddings") is False
        and all(
            not src.get("auto_map")
            and all(src.get(k) in (None, "bfloat16") for k in ("dtype", "torch_dtype"))
            for src in (text, cfg)
        )
        and digest({k: text[k] for k in TEXT}) == digest(TEXT)
        and digest({k: cfg["vision_config"][k] for k in VISION}) == digest(VISION),
        "different hybrid profile",
    )
    hidden = text["hidden_size"]
    table = [text["vocab_size"], hidden]
    decoder = {"embed_tokens.weight": table, "norm.weight": [hidden], "lm_head.weight": table}
    optional = set()

    def add(name, shape, *, allow_fp32=False):
        require(name not in decoder, "duplicate layout key")
        decoder[name] = shape
        if allow_fp32:
            optional.add(name)

    hybrid.check_layers(add, "", text, arch)
    branches = {k: auxiliary.expected(cfg, arch, k) for k in auxiliary.PREFIXES}
    return dict(text=decoder, **branches), optional


def _prefix(names, role, shapes):
    """Pick one namespace for the whole component, never one per tensor."""
    return max(PREFIXES[role], key=lambda p: sum(p + name in names for name in shapes))


def _index(path, groups, optional):
    index, sha = _read(path, files.MAX_JSON, index=True)
    entries, meta = index["weight_map"], index.get("metadata", {})
    require(type(entries) is dict and entries and type(meta) is dict, "invalid index")
    require(
        all(
            type(v) is str
            and re.fullmatch(r"[a-zA-Z0-9._-]+\.safetensors", v)
            and not PureWindowsPath(v).is_reserved()
            for v in entries.values()
        ),
        "unsafe shard names",
    )
    names = set(entries.values())
    require(len(names) == len({name.lower() for name in names}), "ambiguous shard name")
    files._numbered(names)
    expected, overhead, prefixes = {}, {}, {}
    for role, shapes in groups.items():
        prefix = prefixes[role] = _prefix(entries, role, shapes)
        for key, shape in shapes.items():
            name = key if key == "lm_head.weight" else prefix + key
            expected[name] = 2 * math.prod(shape)
            overhead[name] = expected[name] if role == "text" and key in optional else 0
    missing, extra = expected.keys() - entries.keys(), entries.keys() - expected.keys()
    errors = []
    if missing or extra:
        errors.append("index_key_mismatch")
    # Each allowed FP32 exception here is a 48-element A_log or dt_bias.
    size = meta.get("total_size")
    if "total_size" in meta and (
        type(size) is not int
        or size - sum(expected.values()) not in range(0, sum(overhead.values()) + 1, 2 * 48)
    ):
        errors.append("index_total_size_mismatch")
    peak = None
    if not errors:
        totals = dict.fromkeys(names, 0)
        for k, shard in entries.items():
            totals[shard] += expected[k] + overhead[k]
        peak = max(totals.values())
    return dict(
        sha256=sha,
        prefixes=prefixes,
        shards=len(names),
        matched=len(expected) - len(missing),
        missing=len(missing),
        missing_examples=sorted(missing)[:4],
        unexpected=len(extra),
        peak_shard_payload_upper_bytes=peak,
        errors=errors,
    )


def _report(cfg, arch, index_path):
    groups, optional = _shapes(cfg, arch)
    components = {}
    for role, shapes in groups.items():
        size = sum(math.prod(s) for s in shapes.values())
        components[role] = dict(
            profile=auxiliary.PROFILES.get(role, "qwen3_5_text"),
            tensors=len(shapes),
            parameters=size,
            bf16_bytes=2 * size,
            shapes_sha256=digest(shapes),
        )
    count = sum(x["parameters"] for x in components.values())
    upper = 2 * count + 2 * sum(math.prod(groups["text"][k]) for k in optional)
    # This peak models one unsharded request at max context with MTP disabled.
    # No runtime, visual activations, workspaces, allocator padding or graph pools.
    _, cache = switch_space._cache(
        dict(dtype="BF16", structure=arch["features"]),
        dict(tp=1, pp=1, mtp=0, max_num_seqs=1, max_model_len=TEXT["max_position_embeddings"]),
    )
    index = None
    if index_path is not None:
        try:
            index = _index(index_path, groups, optional)
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError, OSError, RecursionError, OverflowError):
            index = dict(errors=["invalid_index_metadata"])
    reasons = ["missing_index"] if index is None else index["errors"]
    full = [i for i, t in enumerate(arch["layer_types"]) if t == "full_attention"]
    return dict(
        status="config_only"
        if index is None
        else "index_mismatch"
        if reasons
        else "index_keys_match",
        config_sha256=arch["sha256"],
        layers=dict(
            full_attention=len(full),
            linear_attention=len(arch["layer_types"]) - len(full),
            full_indices=full,
            linear_indices=[i for i in range(len(arch["layer_types"])) if i not in full],
        ),
        components=components,
        text_examples={
            k: v
            for k, v in groups["text"].items()
            if not k.startswith("layers.") or k.startswith(("layers.0.", "layers.3."))
        },
        expected_tensors=sum(x["tensors"] for x in components.values()),
        estimated_parameters=count,
        estimated_weight_bytes=2 * count,
        memory=dict(
            scope="unsharded_one_text_request_no_mtp_no_workspace",
            context_tokens=TEXT["max_position_embeddings"],
            fp32_optional_tensors=len(optional),
            weight_upper_bytes=upper,
            cache_bytes=cache,
            weights_plus_cache_upper_bytes=upper + cache["total"],
            measured_peak_bytes=None,
        ),
        index=index,
        blockers=[*reasons, "need_full_inventory", "need_independent_auxiliary_review"],
    )


def inspect(path):
    """Pass a config file alone, or a folder to also inspect its index. Never admit."""
    require(not os.fspath(path).startswith(("//", "\\\\")), "local input required")
    root = Path(os.path.abspath(path))
    for p in (*reversed(root.parents), root):
        require(files._plain(p.lstat()), "expected a local path without links")
    directory = stat.S_ISDIR(root.lstat().st_mode)
    cfg_path = root / "config.json" if directory else root
    cfg, sha = _read(cfg_path, 4 << 20)
    result = dict(
        schema="switch-large-layout/v1",
        weights_verified=False,
        reviewed=False,
        device_requested=False,
        deployment_permitted=False,
    )
    try:
        arch = checkpoint.inspect_config(cfg_path)
        require(arch["sha256"] == sha, "different configuration")
        result.update(_report(cfg, arch, root / files.INDEX if directory else None))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        result.update(status="unsupported", config_sha256=sha, blockers=["different_layout"])
    return result
