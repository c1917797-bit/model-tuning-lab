"""Audit declared auxiliary branches independently from the text tensor inventory.

Profiles are structural hypotheses. A match needs a separately reviewed source
and reference layout in the implementation catalog before admission.
"""

from __future__ import annotations

import math
import re

import switch_hybrid_layout as hybrid
import switch_vision_layout
from switch_trial import digest, require

PROCESSORS = (
    "preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
)
PREFIXES = {
    "mtp": ("mtp.", "model.mtp.", "model.language_model.mtp."),
    "vision": ("model.visual.", "visual."),
}
PROFILES = {"mtp": "shared-dense-full-attention-v1", "vision": "qwen3vl-vision-v1"}
SPECIAL = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")


def _mtp(text, config, count):
    """One explicit, dense, shared-embedding profile, never a guess about a release."""
    require(0 < count <= 256, "unsupported MTP depth")
    require(
        text.get("mtp_use_dedicated_embeddings", config.get("mtp_use_dedicated_embeddings"))
        is False,
        "need explicit shared embeddings",
    )
    hidden = text["hidden_size"]
    width = hybrid._positive(text, "intermediate_size")
    gated = text.get("attn_output_gate", True)
    require(type(gated) is bool, "invalid MTP output gate")
    for src in (config, text):
        for key, value in (
            ("mtp_hidden_size", hidden),
            ("mtp_intermediate_size", width),
            ("mtp_num_attention_heads", text["num_attention_heads"]),
            ("mtp_num_key_value_heads", text["num_key_value_heads"]),
            ("mtp_attn_output_gate", gated),
            ("mtp_attention_bias", text.get("attention_bias", False)),
            ("mtp_layer_types", ["full_attention"] * count),
        ):
            if key in src:
                require(digest(src[key]) == digest(value), "unsupported " + key)
    shapes = {
        "pre_fc_norm_embedding.weight": [hidden],
        "pre_fc_norm_hidden.weight": [hidden],
        "fc.weight": [hidden, 2 * hidden],
        "norm.weight": [hidden],
    }
    for i in range(count):
        prefix = f"layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            shapes[prefix + norm + ".weight"] = [hidden]
        hybrid._full(shapes.__setitem__, prefix + "self_attn.", text, gated)
        hybrid._mlp(shapes.__setitem__, prefix + "mlp.", hidden, width)
    return shapes


def expected(config, arch, role):
    text = config.get("text_config", config)
    require(arch["model_type"] in ("qwen3_5", "qwen3_5_text"), "unreviewed auxiliary family")
    if role == "mtp":
        return _mtp(text, config, arch["features"]["mtp_layers"])
    vision = config.get("vision_config", text.get("vision_config"))
    return switch_vision_layout.expected(vision, text["hidden_size"])


def requirements(config, arch):
    """Describe the candidate shapes even when only a pair of configs is available."""
    result = {}
    for role in PREFIXES:
        if role not in arch["nodes"]:
            continue
        row = dict(profile=PROFILES[role], status="needs_weights")
        try:
            shapes = expected(config, arch, role)
        except (ValueError, KeyError, TypeError) as error:
            row.update(status="unsupported", reason=str(error))
        else:
            row.update(
                expected_tensors=len(shapes),
                expected_elements=sum(math.prod(s) for s in shapes.values()),
                shapes_sha256=digest(shapes),
            )
        result[role] = row
    return result


def _check_inputs(config, files, vocab):
    text = config.get("text_config", config)
    v = config.get("vision_config", text.get("vision_config"))
    tokens = [config.get(k, text.get(k)) for k in SPECIAL]
    require(
        all(type(i) is int and i in vocab for i in tokens) and len(set(tokens)) == len(tokens),
        "missing, aliased or unknown visual token",
    )
    tc = files["tokenizer_config.json"]
    for name, number in zip(SPECIAL, tokens):
        key = name[:-3]
        for src in (tc, files.get("special_tokens_map.json", {})):
            if name in src:
                require(type(src[name]) is int and src[name] == number, "visual token id drift")
            if key in src:
                value = src[key]
                token = value.get("content") if isinstance(value, dict) else value
                require(vocab[number] == token, "visual token mapping drift")
    found = set()
    for name in PROCESSORS:
        if name not in files:
            continue
        data = files[name]
        rows = [(k, data[k]) for k in ("image_processor", "video_processor") if k in data]
        # A processor wrapper may carry only a class name. It cannot supply
        # missing geometry, nor override geometry stored in another file.
        geometry = {"patch_size", "temporal_patch_size", "merge_size", "spatial_merge_size"}
        if (not rows and name != "processor_config.json") or geometry.intersection(data):
            rows.append(
                ("video_processor" if name.startswith("video_") else "image_processor", data)
            )
        for kind, proc in rows:
            require(isinstance(proc, dict) and not proc.get("auto_map"), "invalid visual processor")
            if "spatial_merge_size" in proc:
                require(
                    type(proc["spatial_merge_size"]) is int
                    and proc["spatial_merge_size"] == v["spatial_merge_size"],
                    "mismatched processor spatial_merge_size",
                )
            for key, dim in (
                ("patch_size", "patch_size"),
                ("temporal_patch_size", "temporal_patch_size"),
                ("merge_size", "spatial_merge_size"),
            ):
                require(
                    type(proc.get(key)) is int and proc[key] == v[dim],
                    "missing or mismatched processor " + key,
                )
            found.add(kind)
    require(found == {"image_processor", "video_processor"}, "need image and video geometry")


def inspect(config, arch, files, vocab, extra, dtype):
    """Only physical tensors enter the unverified count. Absence is a separate finding."""
    summary = {}
    for role, prefixes in PREFIXES.items():
        by_prefix = {
            p: {k[len(p) :]: v for k, v in extra.items() if k.startswith(p)} for p in prefixes
        }
        active = [p for p, rows in by_prefix.items() if rows]
        declared = role in arch["nodes"]
        if not declared and not active:
            continue
        row = summary[role] = dict(
            declared=declared, profile=PROFILES[role], tensors=sum(map(len, by_prefix.values()))
        )
        if not declared:
            row["status"] = "undeclared"
            continue
        if not active:
            row["status"] = "missing"
            continue
        if len(active) != 1:
            row["status"] = "ambiguous_prefix"
            continue
        row["prefix"] = active[0]
        tensors = by_prefix[active[0]]
        layout = {k: [t["shape"], t["dtype"]] for k, t in tensors.items()}
        row["layout_sha256"] = digest(layout)
        try:
            shapes = expected(config, arch, role)
        except (ValueError, KeyError, TypeError) as error:
            row.update(status="unsupported", reason=str(error))
            continue
        wrong = {k for k in shapes.keys() & layout.keys() if [shapes[k], dtype] != layout[k]}
        row["expected_tensors"] = len(shapes)
        row["differences"] = {}
        for tag, names in (
            ("missing", shapes.keys() - layout.keys()),
            ("extra", layout.keys() - shapes.keys()),
            ("incompatible", wrong),
        ):
            if names:
                row["differences"][tag] = dict(count=len(names), examples=sorted(names)[:3])
        if row["differences"]:
            row["status"] = "layout_mismatch"
            continue
        if role == "vision":
            try:
                _check_inputs(config, files, vocab)
            except ValueError as error:
                row.update(status="input_mismatch", reason=str(error))
                continue
        row["status"] = "shape_match"
    return summary


def _proof(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) and value != "0" * 64


def gaps(checkpoints, reviews):
    """Do not let extra tensors, a missing branch, or a stale reference clear a switch."""
    sides = {"source", "target"}
    require(isinstance(reviews, dict) and set(reviews) <= sides, "unexpected layout review")
    missing = {}
    for side in sorted(sides):
        info = checkpoints[side]
        branches = info.get("auxiliary", {})
        reviewed = reviews.get(side, {})
        require(
            isinstance(reviewed, dict) and set(reviewed) <= set(branches),
            "layout review for unknown branch",
        )
        errors = {}
        unknown = info["unverified_layout_tensors"]
        for role, row in branches.items():
            status = row["status"]
            if status != "shape_match":
                unknown -= row["tensors"]
                errors[role] = status
                continue
            if role not in reviewed:
                errors[role] = "need_independent_reference"
                continue
            proof = reviewed[role]
            require(
                isinstance(proof, dict)
                and proof.get("reviewed") is True
                and proof.get("manifest_sha256") == digest(info)
                and proof.get("layout_sha256") == row["layout_sha256"]
                and proof.get("profile") == row["profile"]
                and _proof(proof.get("model_source_sha256"))
                and _proof(proof.get("review_sha256"))
                and len(
                    {
                        proof["model_source_sha256"],
                        proof["review_sha256"],
                        proof["manifest_sha256"],
                        proof["layout_sha256"],
                    }
                )
                == 4,
                f"invalid {side} {role} layout reference",
            )
        if unknown:
            errors["unclassified_tensors"] = unknown
        if errors:
            missing[side] = errors
    return missing
