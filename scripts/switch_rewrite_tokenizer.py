"""Verify untemplated ChatML with a local tokenizer.json. No model loads or dynamic code."""

import hashlib
import json
import os
from pathlib import Path
import re

import switch_checkpoint as checkpoint
from switch_trial import digest, require
from switch_tuning import bound_sha


_START, _END = "<|im_start|>", "<|im_end|>"
_MARK = re.compile(r"<\|[^|]*\|>")


def _raw_contract(files, text):
    tok, tc = files["tokenizer.json"], files["tokenizer_config.json"]
    require(not text.get("auto_map"), "untrusted text config")
    for key in ("add_bos_token", "add_eos_token", "add_special_tokens", "split_special_tokens"):
        require(tc.get(key, False) is False, "implicit tokenizer boundaries")
    for key in ("truncation", "padding"):
        require(
            tok.get(key) is None and tc.get(key) in (None, False), "padding or truncation enabled"
        )
    model = tok["model"]
    require(
        model["type"] == "BPE" and model.get("dropout") in (None, 0),
        "expected deterministic Qwen BPE",
    )
    for key in ("tokenizer_file", "vocab_file", "merges_file", "fast_tokenizer_files"):
        require(not tc.get(key), "indirect tokenizer source")


def _markers(encoder, files, text):
    tc = files["tokenizer_config.json"]
    added = encoder.get_added_tokens_decoder()
    markers = {}
    for token in (_START, _END):
        i = encoder.token_to_id(token)
        mark = added.get(i)
        require(
            mark is not None
            and mark.special
            and mark.content == token
            and not (mark.lstrip or mark.rstrip or mark.normalized or mark.single_word)
            and encoder.encode(token, add_special_tokens=False).ids == [i],
            "ChatML marker must be an exact atomic special token",
        )
        declared = tc.get("added_tokens_decoder", {}).get(str(i))
        if declared is not None:
            for flag in ("special", "lstrip", "rstrip", "normalized", "single_word"):
                require(
                    declared.get(flag, getattr(mark, flag)) is getattr(mark, flag),
                    "conflicting ChatML marker declaration",
                )
        markers[token] = i
    forbidden = {i for i, token in added.items() if token.special} - set(markers.values())
    eos_confirmed = False
    for src in (
        text,
        files["config.json"],
        tc,
        files.get("generation_config.json", {}),
        files.get("special_tokens_map.json", {}),
        files["tokenizer.json"]["model"],
    ):
        for role in ("bos", "pad", "unk", "eos"):
            token = src.get(role + "_token")
            if type(token) is dict:
                token = token.get("content")
            declared = src.get(role + "_token_id")
            ids = set(declared if type(declared) is list else [declared])
            if token is not None:
                number = encoder.token_to_id(token)
                require(number is not None, "unknown tokenizer special ID")
                ids.add(number)
            ids.discard(None)
            if role == "eos" and ids:
                require(markers[_END] in ids, "ChatML end is not a stop token")
                eos_confirmed = True
                ids.remove(markers[_END])
            forbidden.update(ids)
    require(eos_confirmed, "missing ChatML stop token")
    require(not forbidden.intersection(markers.values()), "aliased ChatML markers")
    return markers, forbidden


def _encoder(files, text, n):
    try:
        import tokenizers
    except ImportError:
        raise ValueError("local tokenizers runtime required") from None

    _raw_contract(files, text)
    _, ids = checkpoint._tokenizer(files, text, n)
    try:
        # Consume only the previously parsed metadata, never a path from the bundle.
        encoder = tokenizers.Tokenizer.from_str(
            json.dumps(files["tokenizer.json"], ensure_ascii=False)
        )
    except Exception:
        raise ValueError("invalid native tokenizer JSON") from None
    require(
        encoder.truncation is None
        and encoder.padding is None
        and encoder.num_special_tokens_to_add(False) == 0
        and encoder.encode("", add_special_tokens=False).ids == [],
        "implicit truncation, padding or special token postprocessing",
    )
    require(
        encoder.get_vocab() == {s: i for i, s in ids.items()},
        "tokenizer sidecars and runtime vocabulary disagree",
    )
    markers, forbidden = _markers(encoder, files, text)
    return encoder, ids, markers, forbidden, tokenizers.__version__


def _boundaries(prompt, markers):
    # This particular corpus joins im_end and im_start without inserting a newline.
    parts = prompt.split(_END + _START)
    require(
        len(parts) >= 3
        and len(parts) % 2 == 1
        and parts[0].startswith(_START + "system")
        and parts[-1] == "assistant"
        and all(
            part.startswith("user" if i % 2 else "assistant") for i, part in enumerate(parts[1:], 1)
        ),
        "unexpected ChatML roles or template",
    )
    tags = list(_MARK.finditer(prompt))
    require(
        len(tags) == 2 * len(parts) - 1
        and all(m[0] == (_END if i % 2 else _START) for i, m in enumerate(tags)),
        "misplaced ChatML boundaries",
    )
    return [(markers[m[0]], m.span()) for m in tags]


def _request(i, prompt, encoder, ids, markers, forbidden):
    require(type(prompt) is str and prompt, f"request {i}: invalid raw prompt")
    try:
        expected = _boundaries(prompt, markers)
    except ValueError:
        raise ValueError(f"request {i}: invalid raw ChatML template") from None
    try:
        raw = prompt.encode("utf-8")
        encoding = encoder.encode(prompt, add_special_tokens=False)
        sequence = encoding.ids
        decoded = encoder.decode(sequence, skip_special_tokens=False).encode("utf-8")
    except Exception:
        raise ValueError(f"request {i}: native encoding or decoding failed") from None
    require(
        sequence
        and not encoding.overflowing
        and all(encoding.attention_mask)
        and not any(encoding.special_tokens_mask),
        f"request {i}: implicit padding, truncation or token insertion",
    )
    require(
        all(t in ids and t not in forbidden for t in sequence),
        f"request {i}: unknown, out-of-range or forbidden special token",
    )
    actual = [(t, offset) for t, offset in zip(sequence, encoding.offsets) if t in markers.values()]
    require(actual == expected, f"request {i}: ChatML token or position drift")
    require(decoded == raw, f"request {i}: raw UTF-8 round trip failed")
    return dict(
        input_tokens=len(sequence),
        input_ids_sha256=digest(sequence),
        prompt_sha256=hashlib.sha256(raw).hexdigest(),
    )


def inspect(folder, prompts):
    """Return redacted per-request counts and exact stream digests, in request order."""
    require(
        type(prompts) is dict and prompts and all(bound_sha(k) for k in prompts),
        "need an ordered non-empty request digest map",
    )
    require(
        not os.fspath(folder).startswith(("//", "\\\\")), "expected a local tokenizer directory"
    )
    root = Path(os.path.abspath(folder))
    try:
        checkpoint._inventory(root)
        files, hashes = checkpoint._read(root)
        config = files["config.json"]
        text = config.get("text_config", config)
        arch = checkpoint.inspect_config(root)
        require(arch["sha256"] == hashes["config.json"], "model config drift")
        n, context = text["vocab_size"], text["max_position_embeddings"]
        require(
            all(type(v) is int and 0 < v < 2**31 for v in (n, context)),
            "invalid model vocabulary or context",
        )
        for field in ("vocab_size", "max_position_embeddings"):
            require(
                digest(config.get(field, text[field])) == digest(text[field]),
                "conflicting text dimensions",
            )
        encoder, ids, markers, forbidden, version = _encoder(files, text, n)
    except (
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        UnicodeError,
        json.JSONDecodeError,
    ):
        raise ValueError("missing or malformed tokenizer metadata") from None
    requests = {
        key: _request(i, prompt, encoder, ids, markers, forbidden)
        for i, (key, prompt) in enumerate(prompts.items(), 1)
    }
    special_ids = [
        {k: v for k, v in obj.items() if k.endswith(("_token_id", "_token_ids"))}
        for obj in (config, text)
    ]
    try:
        checkpoint._inventory(root)
        require(checkpoint._read(root)[1] == hashes, "tokenizer metadata changed during encoding")
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ValueError("tokenizer metadata changed during encoding") from None
    config_sha256 = hashes.pop("config.json")
    # Keep fixed-only tokenization usable without a generation file. A serving
    # review additionally needs the observed IDs and their exact file identity.
    generation = files.get("generation_config.json", {}).get("eos_token_id")
    extra = {}
    if generation is not None:
        extra["generation_stops"] = dict(
            stop_ids=generation if type(generation) is list else [generation],
            generation_config_sha256=hashes["generation_config.json"],
        )
    return dict(
        schema="switch-rewrite-tokenizer/v1",
        **extra,
        config_sha256=config_sha256,
        tokenizer_bundle_sha256=digest([hashes, special_ids]),
        tokenizer_json_sha256=hashes["tokenizer.json"],
        tokenizers_version=version,
        max_position_embeddings=context,
        vocab_size=n,
        request_order_sha256=digest(list(prompts)),
        requests=requests,
        weights_verified=False,
        service_evidence=False,
    )
