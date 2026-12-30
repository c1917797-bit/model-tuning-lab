"""Read independent raw text and encode with the same local tokenizer as screening."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import switch_large_rank as local
import switch_large_tokens as tokens
import switch_rewrite_dataset as fixed
from switch_trial import digest, require


def _read(rows):
    if isinstance(rows, (Path, str)):
        raw = local._input(rows).read_bytes()
        pin = sha256(raw).hexdigest()
        require(pin != fixed.SHA256, "need a screening corpus independent of query_rewrite")
        rows = [
            json.loads(line.decode("utf-8"), object_pairs_hook=fixed._unique)
            for line in raw.splitlines()
        ]
    else:
        pin = digest(rows)
    require(type(rows) is list and rows, "need independent unlabeled JSONL or a list of raw rows")
    return rows, pin


def _row(i, item):
    if type(item) is str:
        key, text = i, item
    else:
        require(
            type(item) is dict
            and len(item.keys() & {"prompt", "question"}) == 1
            and not item.keys() - {"prompt", "question", "id", "answer"}
            and item.get("answer", "") == "",
            f"row {i}: expected a single unlabeled raw prompt",
        )
        key, text = item.get("id", i), item.get("prompt", item.get("question"))
    require(
        type(key) in (str, int) and str(key).strip() and type(text) is str and text.strip(),
        f"row {i}: empty input or invalid request ID",
    )
    return key, text


def _encoder(root, case, metadata):
    """Return a checked in-memory native encoder and the target metadata used to create it."""
    import tokenizers

    root = local._local(root)
    tokens.checkpoint._inventory(root)
    files, hashes = tokens.checkpoint._read(root)
    config = files["config.json"]
    text = config.get("text_config", config)
    for key in ("vocab_size", "max_position_embeddings"):
        require(
            type(text[key]) is int
            and 0 < text[key] < 2**31
            and digest(config.get(key, text[key])) == digest(text[key]),
            "different target text dimensions",
        )
    special = [
        {k: v for k, v in obj.items() if k.endswith(("_token_id", "_token_ids"))}
        for obj in (config, text)
    ]
    bundle = digest([{k: v for k, v in hashes.items() if k != "config.json"}, special])
    pin = dict(
        config_sha256=hashes["config.json"],
        tokenizer_bundle_sha256=bundle,
        tokenizers_version=tokenizers.__version__,
    )
    shared = (
        config.get("model_type") == "qwen3_5"
        and text.get("model_type") == "qwen3_5_text"
        and type(text.get("bos_token_id")) is int
        and text["bos_token_id"] == text.get("eos_token_id")
    )
    if metadata is not None:
        require(
            type(metadata) is dict
            and all(metadata.get(k) == v for k, v in pin.items())
            and all(
                metadata.get(k, text[k]) == text[k]
                for k in ("vocab_size", "max_position_embeddings")
            )
            and shared == ("stop_contract" in metadata),
            "different target tokenizer or stop layout",
        )
    if "checkpoints" in case:
        require(
            case["checkpoints"]["target"]["tokenizer_bundle_sha256"] == bundle,
            "wrong target bundle",
        )
    model = case.get("model", {})
    require(
        model.get("config_sha256", pin["config_sha256"]) == pin["config_sha256"],
        "wrong target config",
    )
    if shared:
        encoder = tokens._encode(files, hashes, text, None)
    else:
        encoder = tokens.native._encoder(files, text, text["vocab_size"])[0]
    return encoder, pin, hashes, text["max_position_embeddings"]


def index(target, rows, case, metadata):
    """Keep distinct physical texts in input order. Do not retain token arrays or emit answers."""
    root = local._local(target)
    rows, source = _read(rows)
    encoder, pin, hashes, context = _encoder(root, case, metadata)
    official = set(fixed.corpus().values())
    excluded = dict(fixed_overlap=0, duplicate_prompt=0)
    keys, seen = set(), set()
    pool = defaultdict(list)
    for i, item in enumerate(rows, 1):
        key, text = _row(i, item)
        require(key not in keys, f"row {i}: duplicate request ID")
        keys.add(key)
        if text in official:
            excluded["fixed_overlap"] += 1
            continue
        if text in seen:
            excluded["duplicate_prompt"] += 1
            continue
        seen.add(text)
        encoding = encoder.encode(text, add_special_tokens=False)
        ids = encoding.ids
        require(
            ids
            and not encoding.overflowing
            and all(encoding.attention_mask)
            and not any(encoding.special_tokens_mask)
            and encoder.decode(ids, skip_special_tokens=False) == text,
            f"row {i}: lossy encoding, added tokens, truncation or padding",
        )
        slot = dict(
            id=key,
            prompt_sha256=sha256(text.encode("utf-8")).hexdigest(),
            input_ids_sha256=digest(ids),
        )
        pool[len(ids)].append((text, slot))
    require(tokens.checkpoint._read(root)[1] == hashes, "target tokenizer changed during encoding")
    return (
        pool,
        context,
        dict(source_sha256=source, source_rows=len(rows), excluded=excluded, tokenizer=pin),
    )
