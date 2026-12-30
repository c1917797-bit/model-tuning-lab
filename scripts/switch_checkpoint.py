"""Audit local model bytes against reviewed identities. Never load checkpoint code."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

from switch_arch import inspect_config
import switch_auxiliary as auxiliary
from switch_hybrid_layout import check_layers, check_storage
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
    for name in ("config.json", *TOKEN_FILES, *auxiliary.PROCESSORS):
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
                "processor",
                "preprocessor",
                "image_processor",
                "image_preprocessor",
                "video_processor",
                "video_preprocessor",
            )
        ):
            require(p.name in TOKEN_FILES + auxiliary.PROCESSORS, "unverified tokenizer sidecar")
    return files, hashes


_AUTO = ("add_bos_token", "add_eos_token", "add_special_tokens", "split_special_tokens")


def _raw_stops(src):
    """A raw ChatML probe cannot override or synthesize token boundaries."""
    require(
        all(src.get(k, False) is False for k in (*_AUTO, "ignore_eos"))
        and all(src.get(k) in (None, 0) for k in ("min_length", "min_new_tokens"))
        and all(
            src.get(k) is None
            for k in (
                "forced_bos_token_id",
                "forced_eos_token_id",
                "forced_decoder_ids",
                "decoder_start_token_id",
                "suppress_tokens",
                "begin_suppress_tokens",
                "bad_words_ids",
                "stop_strings",
                "stop_tokens",
                "stop_token_ids",
            )
        ),
        "implicit special tokens or competing stop policy",
    )


def _chat_eos(files, text, ids):
    """Recognize only Qwen3.5's explicit end-of-text plus ChatML stop pair."""
    config, tc = files["config.json"], files["tokenizer_config.json"]
    shared = text.get("eos_token_id")

    def named(value):
        return value.get("content") if type(value) is dict else value

    if not (
        config.get("model_type") == "qwen3_5"
        and text.get("model_type") == "qwen3_5_text"
        and type(shared) is int
        and type(text.get("bos_token_id")) is int
        and text["bos_token_id"] == shared
        and ids.get(shared) == "<|endoftext|>"
        and named(tc.get("eos_token")) == "<|im_end|>"
    ):
        return None
    generation = files.get("generation_config.json", {})
    stops = generation.get("eos_token_id")
    require(
        named(tc.get("pad_token")) == ids[shared]
        and type(stops) is list
        and len(stops) == 2
        and all(type(i) is int for i in stops)
        and {ids.get(i) for i in stops} == {ids[shared], "<|im_end|>"}
        and all(
            type(generation.get(k)) is int and generation[k] == shared
            for k in ("bos_token_id", "pad_token_id")
        ),
        "inconsistent eos id or incomplete Qwen3.5 generation stops",
    )
    chat = next(i for i in stops if i != shared)
    special = files.get("special_tokens_map.json", {})
    for src in (text, config, tc, special, generation, files["tokenizer.json"]["model"]):
        _raw_stops(src)
        expected = chat if src is tc or src is special else shared
        value = src.get("eos_token_id")
        require(
            (src is generation or value is None or (type(value) is int and value == expected))
            and (src.get("eos_token") is None or named(src["eos_token"]) == ids[expected])
            and src.get("eos_token_ids") is None,
            "inconsistent eos id across token roles",
        )
    return chat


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
    chat_eos = _chat_eos(files, text, ids)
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
            if role == "eos" and chat_eos is not None and (src is text or src is config):
                # The text model's boundary was checked separately from the chat decoder.
                continue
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
    return dict(token_count=len(ids), vocabulary_sha256=digest(vocab)), ids


def _matrices(info, text, arch, vocab, config=None, *, files=None, token_ids=None):
    """Check stored text parameters, independent of TP runtime packing."""
    if config is None:
        config = text
        check_storage(config, text, arch)
    tensors = info.pop("tensor_info")
    info.pop("shard_hashes")
    hidden = text["hidden_size"]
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
        all(
            src.get(k) in (None, dtype) for src in (config, text) for k in ("dtype", "torch_dtype")
        ),
        "config dtype mismatch",
    )
    checked = set()

    def check(name, shape, *, allow_fp32=False):
        require(
            name in tensors
            and tensors[name]["shape"] == shape
            and (
                tensors[name]["dtype"] == code or (allow_fp32 and tensors[name]["dtype"] == "F32")
            ),
            "missing or incompatible shape/dtype for " + name,
        )
        checked.add(name)

    check(embed, [vocab, hidden])
    check(prefix + "norm.weight", [hidden])
    tied = text.get("tie_word_embeddings", False)
    require(type(tied) is bool, "invalid tied embedding flag")
    if not tied or "lm_head.weight" in tensors:
        check("lm_head.weight", [vocab, hidden])
        if tied:
            require(
                tensors[embed]["sha256"] == tensors["lm_head.weight"]["sha256"],
                "inconsistent tied embeddings",
            )
            info["parameter_count"] -= vocab * hidden
    else:
        # A logical alias participates in the state digest, not the physical inventory.
        logical = {**tensors, "lm_head.weight": tensors[embed]}
        info["weights_sha256"] = digest(
            [
                [k, t["shape"], "torch." + FORMATS[t["dtype"]][1], t["sha256"]]
                for k, t in sorted(logical.items())
            ]
        )
    check_layers(check, prefix, text, arch)
    for k in tensors.keys() - checked:
        require(
            not k.startswith(("model.layers.", "model.language_model.layers.")),
            "unexpected text layer parameter " + k,
        )
    extra = {name: tensors[name] for name in tensors.keys() - checked}
    branches = auxiliary.inspect(config, arch, files, token_ids, extra, code)
    verified = sum(r["tensors"] for r in branches.values() if r["status"] == "shape_match")
    return dict(
        dtype=DTYPES[code],
        text_tensors_checked=len(checked),
        unverified_layout_tensors=len(extra) - verified,
        **(dict(auxiliary=branches, auxiliary_tensors_checked=verified) if branches else {}),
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
    check_storage(config, text, arch)
    vocab, context = text["vocab_size"], text["max_position_embeddings"]
    require(
        all(type(i) is int and i > 0 for i in (vocab, context))
        and arch["sha256"] == hashes.pop("config.json"),
        "invalid model dimensions or changed config",
    )
    tokens, token_ids = _tokenizer(files, text, vocab)
    special_ids = [
        {k: v for k, v in obj.items() if k.endswith(("_token_id", "_token_ids"))}
        for obj in (config, text)
    ]
    processors = {k: v for k, v in files.items() if k != "tokenizer.json"}
    del files
    info = inspect_weights(root)
    layout = _matrices(info, text, arch, vocab, config, files=processors, token_ids=token_ids)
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
        and "auxiliary_layouts" not in catalog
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
    gaps = auxiliary.gaps(manifests, catalog.get("auxiliary_layouts", {}))
    return dict(
        pair_sha256=digest(pair),
        **manifests,
        **({"layout_gaps": gaps} if gaps else {}),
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
