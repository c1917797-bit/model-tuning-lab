"""Audit local model bytes against reviewed identities. Never load checkpoint code."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

from switch_arch import inspect_config
from switch_trial import digest, require
from switch_weight_files import FORMATS, _identity, _inventory, _reader, inspect_weights

TOKEN_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
)
DTYPES = {"F32": "FP32", "F16": "FP16", "BF16": "BF16"}


def _unique(items):
    require(len(items) == len(dict(items)), "duplicate metadata key")
    return dict(items)


def _read(root):
    files, hashes = {}, {}
    required = ("config.json", *TOKEN_FILES[:2])
    for name in ("config.json", *TOKEN_FILES):
        path = root / name
        try:
            identity = _identity(path.lstat())
        except FileNotFoundError:
            require(name not in required, "missing " + name)
            continue
        limit = 128 if name in ("tokenizer.json", "vocab.json", "merges.txt") else 8
        require(0 < identity[2] <= limit << 20, "invalid metadata size")
        with _reader(path, identity) as f:
            raw = f.read(identity[2] + 1)
        require(len(raw) == identity[2], "changed metadata size")
        hashes[name] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8-sig")
        if name.endswith(".json"):
            obj = json.loads(text, object_pairs_hook=_unique)
            require(
                isinstance(obj, dict) and not obj.get("auto_map"),
                "unsupported metadata or auto_map",
            )
            digest(obj)  # Reject non-finite JSON numbers.
            files[name] = obj
    for p in root.iterdir():
        name = p.name.lower()
        if name.startswith(
            (
                "tokenizer",
                "chat_template",
                "vocab.",
                "spiece",
                "sentencepiece",
                "added_tokens",
                "merges.",
            )
        ):
            require(p.name in TOKEN_FILES, "unverified tokenizer sidecar")
    return files, hashes


def _tokenizer(files, text, n):
    tok, tc = files["tokenizer.json"], files["tokenizer_config.json"]
    base = tok["model"]["vocab"]
    require(isinstance(base, dict) and base, "expected a nonempty token-to-id vocabulary")
    if "vocab.json" in files:
        require(digest(files["vocab.json"]) == digest(base), "different vocab.json")
    vocab, ids = {}, {}

    def add(token, i):
        require(
            isinstance(token, str)
            and type(i) is int
            and 0 <= i < n
            and vocab.get(token, i) == i
            and ids.get(i, token) == token,
            "conflicting or out-of-range token",
        )
        vocab[token], ids[i] = i, token

    for t, i in base.items():
        add(t, i)
    for row in tok.get("added_tokens", []):
        add(row["content"], row["id"])
    for t, i in files.get("added_tokens.json", {}).items():
        add(t, i)
    for i, row in tc.get("added_tokens_decoder", {}).items():
        require(i.isdecimal() and str(int(i)) == i, "invalid added token id")
        add(row["content"], int(i))
    config = files["config.json"]
    for role in ("bos", "eos", "pad", "unk"):
        name = role + "_token"
        expected = set()
        for src in (tc, files.get("special_tokens_map.json", {})):
            value = src.get(name)
            if value is not None:
                token = value["content"] if isinstance(value, dict) else value
                require(token in vocab, "unknown " + role + " token")
                expected.add(vocab[token])
        require(len(expected) <= 1, "inconsistent " + role + " token")
        for src in (text, config, tc, files.get("generation_config.json", {})):
            value = src.get(name + "_id")
            if value is None:
                continue
            values = value if role == "eos" and isinstance(value, list) else [value]
            require(
                values
                and all(type(i) is int and i in ids for i in values)
                and expected.issubset(values),
                "inconsistent " + role + " id",
            )
            if role != "eos" or not expected:
                expected.update(values)
    return dict(token_count=len(ids), vocabulary_sha256=digest(vocab))


def _matrices(info, text, arch, vocab):
    """Check stored dense text parameters, independent of TP runtime packing."""
    require(
        not set(arch["nodes"]) & {"quantization"} and not arch["features"]["num_experts"],
        "need a reviewed quantized or expert layout",
    )
    tensors = info.pop("tensor_info")
    info.pop("shard_hashes")
    hidden, width = text["hidden_size"], text["intermediate_size"]
    require(type(width) is int and width > 0, "missing ffn width")
    prefixes = [
        p for p in ("model.", "model.language_model.") if p + "embed_tokens.weight" in tensors
    ]
    require(len(prefixes) == 1, "unknown embedding layout")
    prefix = prefixes[0]
    embed = prefix + "embed_tokens.weight"
    code = tensors[embed]["dtype"]
    require(code in DTYPES and info["weights_sha256"], "unsupported text weights")
    dtype = FORMATS[code][1]
    require(
        all(text.get(k) in (None, dtype) for k in ("dtype", "torch_dtype")), "config dtype mismatch"
    )
    checked = set()

    def check(key, shape):
        name = key + ".weight"
        require(
            name in tensors and tensors[name]["shape"] == shape and tensors[name]["dtype"] == code,
            "missing or incompatible shape/dtype for " + name,
        )
        checked.add(name)

    check(prefix + "embed_tokens", [vocab, hidden])
    check(prefix + "norm", [hidden])
    tied = text.get("tie_word_embeddings", False)
    require(type(tied) is bool, "invalid tied embedding flag")
    if not tied or "lm_head.weight" in tensors:
        check("lm_head", [vocab, hidden])
        if tied:
            require(
                tensors[embed]["sha256"] == tensors["lm_head.weight"]["sha256"],
                "inconsistent tied embeddings",
            )
            info["parameter_count"] -= vocab * hidden
    else:
        tensors["lm_head.weight"] = tensors[embed]
        info["weights_sha256"] = digest(
            [
                [k, t["shape"], "torch." + FORMATS[t["dtype"]][1], t["sha256"]]
                for k, t in sorted(tensors.items())
            ]
        )
    heads = text["num_attention_heads"]
    head = text.get("head_dim", hidden // heads)
    gate = text.get("attn_output_gate", False)
    require(
        type(gate) is bool and head > 0 and ("head_dim" in text or not hidden % heads),
        "unsupported head layout",
    )
    for i, kind in enumerate(arch["layer_types"]):
        layer = prefix + f"layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            check(layer + norm, [hidden])
        for part in ("gate_proj", "up_proj", "down_proj"):
            check(
                layer + "mlp." + part, [hidden, width] if part == "down_proj" else [width, hidden]
            )
        if kind == "full_attention":
            attn = layer + "self_attn."
            check(attn + "q_proj", [heads * head * (1 + int(gate)), hidden])
            for role in ("k", "v"):
                check(attn + role + "_proj", [text["num_key_value_heads"] * head, hidden])
            check(attn + "o_proj", [hidden, heads * head])
            for role in ("q", "k"):
                check(attn + role + "_norm", [head])
        else:
            attn = layer + "linear_attn."
            key = text["linear_num_key_heads"] * text["linear_key_head_dim"]
            val = text["linear_num_value_heads"] * text["linear_value_head_dim"]
            check(attn + "in_proj_qkv", [2 * key + val, hidden])
            check(attn + "in_proj_z", [val, hidden])
            check(attn + "out_proj", [hidden, val])
    layers = {str(i) for i in range(len(arch["layer_types"]))}
    for k in tensors:
        if k.startswith(prefix + "layers."):
            index = k[len(prefix + "layers.") :].partition(".")[0]
            require(index in layers, "unexpected text layer")
    return dict(
        dtype=DTYPES[code],
        text_tensors_checked=len(checked),
        unverified_layout_tensors=len(set(tensors) - checked),
    )


def inventory(root):
    require(not os.fspath(root).startswith(("//", "\\\\")), "expected a local checkpoint path")
    root = Path(os.path.abspath(root))
    _inventory(root)
    files, hashes = _read(root)
    arch = inspect_config(root)
    config = files["config.json"]
    text = config.get("text_config", config)
    require(not text.get("auto_map"), "unsupported text auto_map")
    vocab, context = text["vocab_size"], text["max_position_embeddings"]
    require(
        all(type(i) is int and i > 0 for i in (vocab, context))
        and arch["sha256"] == hashes.pop("config.json"),
        "invalid model dimensions or changed config",
    )
    tokens = _tokenizer(files, text, vocab)
    special_ids = [
        {k: v for k, v in obj.items() if k.endswith(("_token_id", "_token_ids"))}
        for obj in (config, text)
    ]
    del files
    info = inspect_weights(root)
    layout = _matrices(info, text, arch, vocab)
    require(
        _read(root)[1] == dict(hashes, **{"config.json": arch["sha256"]}),
        "metadata changed during scan",
    )
    return dict(
        schema="switch-checkpoint/v1",
        architecture=arch["model_type"],
        config_sha256=arch["sha256"],
        max_position_embeddings=context,
        vocab_size=vocab,
        tokenizer_bundle_sha256=digest([hashes, special_ids]),
        tokenizer_files=hashes,
        weight_index_sha256=info["index_sha256"] or digest(["standalone", info["shards_sha256"]]),
        **info,
        **layout,
        **tokens,
    )


def pin(info, name, revision):
    require(
        all(isinstance(x, str) and x.strip() == x and 0 < len(x) <= 200 for x in (name, revision)),
        "explicit name and revision required",
    )
    return dict(
        name=name,
        revision=revision,
        manifest_sha256=digest(info),
        tokenizer_bundle_sha256=info["tokenizer_bundle_sha256"],
        weights_sha256=info["weights_sha256"],
    )


def verify(case, source, target, catalog, arch):
    """Return no credential for metadata-only planning. A reviewed pin cannot be downgraded."""
    paths = dict(source=Path(source), target=Path(target))
    if (
        "checkpoints" not in case
        and "checkpoints_sha256" not in catalog
        and not any(p.is_dir() for p in paths.values())
    ):
        return None
    pair = case.get("checkpoints")
    require(
        isinstance(pair, dict)
        and pair.keys() == paths.keys()
        and digest(pair) == catalog.get("checkpoints_sha256")
        and all(p.is_dir() for p in paths.values()),
        "require both checkpoint directories and reviewed pair pins",
    )
    manifests = {}
    for side, path in paths.items():
        ref = pair[side]
        info = inventory(path)
        require(
            pin(info, ref["name"], ref["revision"]) == ref
            and info["config_sha256"] == arch[side]["sha256"],
            "different " + side + " checkpoint",
        )
        manifests[side] = info
    dst, model, ref = manifests["target"], case["model"], pair["target"]
    require(
        model["name"] == ref["name"]
        and model.get("revision", ref["revision"]) == ref["revision"]
        and all(
            digest(model[k]) == digest(dst[k])
            for k in ("weight_index_sha256", "parameter_count", "max_position_embeddings", "dtype")
        ),
        "different target metadata",
    )
    if "state_probe" in case:
        require(
            all(case["state_probe"][k] == dst[k] for k in ("weights_sha256", "vocab_size")),
            "state probe does not match stored target",
        )
    refs = catalog.get("target_references")
    if "target_references" in catalog:
        require(
            isinstance(refs, list)
            and len(refs) == len(case["workloads"]) == len(set(refs)) > 0
            and all(re.fullmatch("[0-9a-f]{64}", v) and v != "0" * 64 for v in refs),
            "invalid target references",
        )
    return dict(
        pair_sha256=digest(pair),
        **manifests,
        tokenizer_changed=pair["source"]["tokenizer_bundle_sha256"]
        != ref["tokenizer_bundle_sha256"],
        target_references=refs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    info = inventory(args.directory)
    print(
        json.dumps(
            dict(
                manifest=info,
                pin=pin(info, args.name, args.revision),
                device_requested=False,
                deployment_permitted=False,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
