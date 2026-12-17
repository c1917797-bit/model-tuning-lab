"""Freeze a token-identical native-prefix/PIC TP4 workload before device use."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer


def exact_rows(tokenizer, paragraph, size):
    rows = tokenizer.encode(paragraph, add_special_tokens=False)
    if not rows:
        raise ValueError("the tokenizer produced no tokens for the fixture text")
    return (rows * ((size + len(rows) - 1) // len(rows)))[:size]


def fixture(tokenizer, model):
    common = exact_rows(tokenizer, "Read the documents in this conversation. Use only their stated facts. ", 3072)
    doc = exact_rows(
        tokenizer, "Document Atlas. The cedar inventory belongs to Storage Room Seven. "
        "The duty operator checks the inventory each Friday. "
        "The amber inventory belongs to Storage Room Nine. ", 16384)
    prompt_size = 32768
    cases = []
    for index in range(41):
        extra_rows = 128 + index * 64
        lead = exact_rows(
            tokenizer, f"Report {index}. The following context is specific to report {index}. "
            "The records distinguish a room number from a document number. ", extra_rows)
        if any(lead[:128] == row["prompt_token_ids"][len(common):len(common) + 128] for row in cases):
            raise RuntimeError("independent placements must diverge just after the common prefix")
        start = len(common) + len(lead)
        query = tokenizer.encode("Question: Which storage room holds the cedar inventory? Answer briefly.",
                                 add_special_tokens=False)
        suffix = exact_rows(tokenizer, f"End of the document. Report {index} uses the current inventory. ",
                            prompt_size - start - len(doc) - len(query))
        cases.append({
            "id": f"placement-{index:02}", "prompt_token_ids": common + lead + doc + suffix + query,
            "segment_start": start, "segment_length": len(doc),
        })
    warmups = [
        common + exact_rows(tokenizer, f"Separate warm-up example {n}.", prompt_size - len(common))
        for n in (1, 2)
    ]
    return {
        "model": model, "max_tokens": 1024, "warmups": warmups, "cases": cases,
        "fixture_scope": "synthetic repeated document, separate cold constructor and 40 measured hot requests",
        "native_shared_prefix_tokens": len(common),
        "expected_native_logical_prefix_block_size": 1536,
        "intended_concurrency": 16,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen36")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    manifest = fixture(tokenizer, args.model)
    payload = json.dumps(manifest, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    with args.output.open("xb") as file:
        file.write(payload)
    print(json.dumps({"sha256": hashlib.sha256(payload).hexdigest(),
                      "tokenizer_sha256": hashlib.sha256((args.tokenizer / "tokenizer.json").read_bytes()).hexdigest(),
                      "requests": len(manifest["cases"]), "first_offsets": [
                          row["segment_start"] for row in manifest["cases"][:3]]}))


if __name__ == "__main__":
    main()
