"""Offline raw ChatML for the explicit shared BOS/EOS Qwen3.5 contract only."""

import json
import os
from pathlib import Path

import switch_checkpoint as checkpoint
import switch_rewrite_tokenizer as native
from switch_trial import digest, require
from switch_tuning import bound_sha


_AUDIO_FIRST = 248070
_AUDIO_TAIL = (
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
)


def _restore_tail(encoder, decoder, ids):
    """Some exports declare the final seven added tokens only in the decoder."""
    from tokenizers import AddedToken

    size = encoder.get_vocab_size()
    if size == len(ids):
        return
    require(
        size == _AUDIO_FIRST
        and len(ids) == size + len(_AUDIO_TAIL)
        and min(ids) == 0
        and max(ids) == len(ids) - 1,
        "unexpected tokenizer tail or non-contiguous vocabulary",
    )
    pending = []
    for i, word in enumerate(_AUDIO_TAIL, size):
        expected = dict(
            content=word,
            lstrip=False,
            normalized=False,
            rstrip=False,
            single_word=False,
            special=True,
        )
        declared = decoder.get(str(i))
        require(
            ids[i] == word
            and digest(declared) == digest(expected)
            and encoder.token_to_id(word) is None
            and encoder.id_to_token(i) is None,
            "unverified or conflicting audio token declaration",
        )
        pending.append(AddedToken(**declared))
    require(encoder.add_special_tokens(pending) == len(pending), "failed to append audio tokens")
    for i, word in enumerate(_AUDIO_TAIL, size):
        require(_atomic(encoder, decoder, word) == i, "audio token ID drift")


def _atomic(encoder, decoder, token):
    i = encoder.token_to_id(token)
    mark = encoder.get_added_tokens_decoder().get(i)
    require(
        mark is not None
        and mark.special
        and mark.content == token
        and not (mark.lstrip or mark.rstrip or mark.normalized or mark.single_word)
        and encoder.encode(token, add_special_tokens=False).ids == [i],
        "need an exact atomic special token",
    )
    declared = decoder.get(str(i), {})
    require(
        all(
            k not in declared or digest(declared[k]) == digest(getattr(mark, k))
            for k in ("content", "special", "lstrip", "rstrip", "normalized", "single_word")
        ),
        "different special token metadata",
    )
    return i


def _contract(files, text, ids, encoder, generation_sha):
    start, end = native._START, native._END
    tc = files["tokenizer_config.json"]
    decoder = tc.get("added_tokens_decoder", {})
    markers = {token: _atomic(encoder, decoder, token) for token in (start, end)}
    shared = text["bos_token_id"]
    require(
        shared in ids
        and shared != markers[start]
        and _atomic(encoder, decoder, ids[shared]) == shared,
        "shared BOS/EOS requires its own atomic special token or the ChatML end",
    )
    generation = files.get("generation_config.json", {})
    stop = generation.get("eos_token_id")
    stop = stop if type(stop) is list else [stop]
    require(
        generation_sha
        and all(type(i) is int and i in ids for i in stop)
        and len(stop) == len(set(stop))
        and set(stop) == {shared, markers[end]},
        "need exact explicit generation stop IDs",
    )
    forbidden = {i for i, t in encoder.get_added_tokens_decoder().items() if t.special}
    aliases = {}
    chat_eos = checkpoint._chat_eos(files, text, ids)
    special = files.get("special_tokens_map.json", {})
    for src in (
        text,
        files["config.json"],
        generation,
        tc,
        special,
        files["tokenizer.json"]["model"],
    ):
        checkpoint._raw_stops(src)
        for key, value in src.items():
            if value is None or key in checkpoint._AUTO:
                continue
            require(not key.endswith("_token_ids"), "unreviewed alternate special token IDs")
            if key.endswith("_token"):
                name = value.get("content") if type(value) is dict else value
                require(type(name) is str, "invalid named special token")
                values = [encoder.token_to_id(name)]
                role = key[:-6]
            elif key.endswith("_token_id"):
                values = value if key == "eos_token_id" and type(value) is list else [value]
                role = key[:-9]
            else:
                continue
            require(
                values and all(type(i) is int and i in ids for i in values),
                "unknown special token ID",
            )
            if role == "eos":
                expected = (
                    chat_eos if chat_eos is not None and (src is tc or src is special) else shared
                )
                require(
                    expected in values
                    and set(values) <= set(stop)
                    and len(values) == len(set(values)),
                    "inconsistent EOS metadata",
                )
            elif role == "bos":
                require(values == [shared], "inconsistent BOS metadata")
            elif role in ("im_start", "im_end"):
                require(values == [markers["<|" + role + "|>"]], "different ChatML marker")
            else:
                require(
                    aliases.setdefault(role, values) == values
                    and not set(values).intersection(markers.values()),
                    "conflicting or aliased special token",
                )
                forbidden.update(values)
    contract = dict(
        schema="switch-large-stop/v1",
        stop_ids=stop,
        automatic_special_tokens=False,
        shared_bos_eos_id=shared,
        im_start_id=markers[start],
        im_end_id=markers[end],
        generation_config_sha256=generation_sha,
    )
    # _request verifies every occurrence against the exact raw marker offsets.
    return contract, markers, forbidden - set(markers.values())


def _encode(files, hashes, text, prompts):
    import tokenizers

    n, context = text["vocab_size"], text["max_position_embeddings"]
    config = files["config.json"]
    for key in ("vocab_size", "max_position_embeddings"):
        require(
            type(text[key]) is int
            and 0 < text[key] < 2**31
            and digest(config.get(key, text[key])) == digest(text[key]),
            "different text dimensions",
        )
    native._raw_contract(files, text)
    _, ids = checkpoint._tokenizer(files, text, n)
    try:
        encoder = tokenizers.Tokenizer.from_str(
            json.dumps(files["tokenizer.json"], ensure_ascii=False)
        )
    except Exception:
        raise ValueError("invalid native tokenizer JSON") from None
    _restore_tail(encoder, files["tokenizer_config.json"].get("added_tokens_decoder", {}), ids)
    require(
        encoder.truncation is None
        and encoder.padding is None
        and encoder.num_special_tokens_to_add(False) == 0
        and encoder.encode("", add_special_tokens=False).ids == []
        and encoder.get_vocab() == {s: i for i, s in ids.items()},
        "implicit token processing or vocabulary drift",
    )
    contract, markers, forbidden = _contract(
        files, text, ids, encoder, hashes.get("generation_config.json")
    )
    if prompts is None:
        return encoder
    requests = {
        key: native._request(i, prompt, encoder, ids, markers, forbidden)
        for i, (key, prompt) in enumerate(prompts.items(), 1)
    }
    special = [
        {k: v for k, v in obj.items() if k.endswith(("_token_id", "_token_ids"))}
        for obj in (config, text)
    ]
    bundle = {k: v for k, v in hashes.items() if k != "config.json"}
    return dict(
        schema="switch-rewrite-tokenizer/v1",
        config_sha256=hashes["config.json"],
        tokenizer_bundle_sha256=digest([bundle, special]),
        tokenizer_json_sha256=hashes["tokenizer.json"],
        tokenizers_version=tokenizers.__version__,
        max_position_embeddings=context,
        vocab_size=n,
        request_order_sha256=digest(list(prompts)),
        requests=requests,
        stop_contract=contract,
        weights_verified=False,
        service_evidence=False,
    )


def inspect(root, prompts):
    """Keep the original route for every model without this exact metadata conflict."""
    require(
        type(prompts) is dict and prompts and all(map(bound_sha, prompts)), "request digest map"
    )
    return _validated(root, prompts)


def encoder(root):
    """Return the same in-memory shared-boundary tokenizer used for preflight."""
    return _validated(root, None)


def _validated(root, prompts):
    require(not os.fspath(root).startswith(("//", "\\\\")), "need a local tokenizer")
    root = Path(os.path.abspath(root))
    try:
        checkpoint._inventory(root)
        files, hashes = checkpoint._read(root)
        config = files["config.json"]
        text = config.get("text_config", {})
        if not (
            config.get("model_type") == "qwen3_5"
            and text.get("model_type") == "qwen3_5_text"
            and type(text.get("bos_token_id")) is int
            and type(text.get("eos_token_id")) is int
            and text["bos_token_id"] == text["eos_token_id"]
        ):
            require(prompts is not None, "CPU encoder requires shared Qwen3.5 BOS/EOS")
            del files
            return native.inspect(root, prompts)
        require(
            checkpoint.inspect_config(root)["sha256"] == hashes["config.json"],
            "model configuration changed",
        )
        result = _encode(files, hashes, text, prompts)
        del files
        checkpoint._inventory(root)
        require(checkpoint._read(root)[1] == hashes, "tokenizer metadata changed during encoding")
        return result
    except (OSError, KeyError, TypeError, IndexError, AttributeError, ImportError, OverflowError):
        raise ValueError("missing or malformed tokenizer metadata or runtime") from None
