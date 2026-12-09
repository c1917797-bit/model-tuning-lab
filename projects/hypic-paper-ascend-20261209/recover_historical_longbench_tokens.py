"""Try original-order short contexts that fit the historical Qwen prompt cap.

Every selection is provisional. Write a dataset only when the complete file
matches the archived 127-row SHA, without truncating or editing any sample.
"""

import argparse
from collections.abc import Mapping
import hashlib
import itertools
import json
from pathlib import Path
import time

from hypic_historical_scoring import historical_evaluator
from make_hypic_task_manifest import TOKENIZER_FILES
from recover_historical_longbench import PUBLIC_SHA256, HISTORICAL_SHA256


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--model-root", type=Path, required=True)
    args = parser.parse_args()
    identities = {name: sha((args.model_root / name).read_bytes()) for name in TOKENIZER_FILES}
    if identities != TOKENIZER_FILES:
        raise ValueError("tokenizer files differ from the historical Qwen model")
    raw = args.source.read_bytes()
    if sha(raw) != PUBLIC_SHA256:
        raise ValueError("public source differs from its fixed byte identity")
    rows = json.loads(raw)
    del raw
    if len(rows) != 503 or len({row["_id"] for row in rows}) != 503:
        raise ValueError("expected 503 distinct original samples")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_root, local_files_only=True, trust_remote_code=False)
    ruler = historical_evaluator()
    lengths, started = {}, time.monotonic()
    for index, row in enumerate(rows):
        if row["length"] != "short":
            continue
        content, _ = ruler.build_case("longbenchv2", row)
        encoded = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False,
                                                truncation=False)
        ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
        if not isinstance(ids, list) or not ids or any(type(token) is not int for token in ids):
            raise ValueError("original native chat IDs must be a flat integer list")
        lengths[index] = len(ids)
    thresholds = (31744, 32768, 38912, 39936, 40000, 40960)
    candidates = {f"short-full-AIS-prompt-at-most-{cap}":
                  [row for index, row in enumerate(rows) if index in lengths and lengths[index] <= cap]
                  for cap in thresholds}
    smallest = set(sorted(lengths, key=lengths.get)[:127])
    candidates["short-smallest127-in-original-order"] = [
        row for index, row in enumerate(rows) if index in smallest]
    counts = {name: len(selected) for name, selected in candidates.items()}
    print(json.dumps({"status": "provisional_selections_only", "source_short_count": len(lengths),
                      "selection_sizes": counts, "tokenization_seconds": time.monotonic() - started}), flush=True)
    tried, seen_selections = 0, set()
    # Common file writers first; then broader formatting variants. Reuse each
    # serialization for both line endings and trailing-newline possibilities.
    formats = [(False, 2, False, False), (False, 4, False, False), (False, None, False, False)]
    formats += list(itertools.product((False, True), (None, 0, 2, 4), (False, True), (False, True)))
    for name, selected in candidates.items():
        if len(selected) != 127:
            continue
        signature = tuple(row["_id"] for row in selected)
        if signature in seen_selections:
            continue
        seen_selections.add(signature)
        seen_formats = set()
        for ascii_only, indent, sorted_keys, compact in formats:
            fmt = ascii_only, indent, sorted_keys, compact
            if fmt in seen_formats:
                continue
            seen_formats.add(fmt)
            text = json.dumps(selected, ensure_ascii=ascii_only, indent=indent, sort_keys=sorted_keys,
                              separators=(",", ":") if compact else None)
            for newline, trailing in itertools.product(("\n", "\r\n"), (False, True)):
                normalized = text if newline == "\n" else text.replace("\n", newline)
                encoded = (normalized + (newline if trailing else "")).encode("utf-8")
                tried += 1
                if sha(encoded) != HISTORICAL_SHA256:
                    continue
                with args.destination.open("xb") as file:
                    file.write(encoded)
                result = {"status": "exact_historical_bytes_recovered", "path": str(args.destination),
                          "source_sha256": PUBLIC_SHA256, "historical_sha256": HISTORICAL_SHA256,
                          "cases": 127, "bytes": len(encoded), "selection": name,
                          "format": {"ensure_ascii": ascii_only, "indent": indent, "sort_keys": sorted_keys,
                                     "compact": compact, "newline": repr(newline), "trailing_newline": trailing},
                          "attempts": tried, "no_original_sample_edited_or_truncated": True}
                print(json.dumps(result), flush=True)
                return 0
    print(json.dumps({"status": "not_recovered", "attempts": tried,
                      "selection_sizes": counts, "no_dataset_written": True}), flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
