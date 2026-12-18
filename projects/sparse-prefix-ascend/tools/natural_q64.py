"""Freeze a separate Q64 performance workload from LongBench v2, offline.

Use the first 34 eligible records in file order. Do not select by overlap,
duplicate a shorter source, or score these context-truncated questions.
Only hashes and aggregate counts are printed. No model or service is loaded.
"""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path


DATA_SHA = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
TOKENIZER_SHA = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
LENGTH, OUTPUT, BATCH, WARM = 65536, 512, 32, 2
# Frozen validation/prefix_longbench.py constants. No extra EOS or padding.
CHAT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PROMPT = (
    "Please read the following text and answer the questions below.\n <text> \n "
    "{context} \n </text> \n \n What is the correct answer to this question: "
    "{question} \n \n Choices: \n (A) {choice_A} \n (B) {choice_B} \n "
    "(C) {choice_C} \n (D) {choice_D} \n Let’s think step by step. Based on "
    "the above, what is the single, most likely answer choice? Format your "
    'response as follows: "The correct answer is (insert answer here)'
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def pack(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def template(source=None):
    if source is None:
        return CHAT.format(PROMPT)
    # Read constants only, never execute a module supplied on the command line.
    literals = {node.targets[0].id: ast.literal_eval(node.value)
                for node in ast.parse(source.read_bytes()).body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("PUBLIC", "PROMPT", "CHAT")}
    require(literals == dict(PUBLIC=DATA_SHA, CHAT=CHAT, PROMPT=PROMPT), "template changed")
    return literals["CHAT"].format(literals["PROMPT"])


def fit(row, tokenizer, layout, length):
    """Re-tokenize actual Unicode prefixes. Never cut the question or splice IDs."""
    header, tail = layout.split("{context}")
    tail = tail.format(**row)
    text = row["context"]
    require(isinstance(text, str) and text, "missing context")

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    full = encode(header + text + tail)
    n = len(full)
    if n < length:
        return n, None
    if n == length:
        return n, (len(text), full.ids)
    # Account for boundary merges and multi-token Unicode characters. Estimate
    # the cut, correct it by the observed length delta, then check neighbors.
    # A finite search miss is counted separately from a short source.
    offsets = full.offsets
    guess = length - len(encode(tail))
    nearby = [guess + d for d in (0, -1, 1, -2, 2, -3, 3, -4, 4)]
    seen = set()
    while nearby and len(seen) < 12:
        index = nearby.pop(0)
        if not 0 < index <= n:
            continue
        cut = offsets[index-1][1] - len(header)
        if not 0 < cut < len(text) or cut in seen:
            continue
        seen.add(cut)
        result = encode(header + text[:cut] + tail)
        if len(result) == length:
            return n, (cut, result.ids)
        nearby.insert(0, index + length - len(result))
    return n, None


def select(rows, tokenizer, layout, length=LENGTH, count=WARM+BATCH):
    selected, records = [], []
    skipped = Counter(short=0, unmatched_cut=0)
    for i, row in enumerate(rows):
        n, fitted = fit(row, tokenizer, layout, length)
        if fitted is None:
            skipped["short" if n < length else "unmatched_cut"] += 1
            continue
        chars, ids = fitted
        require(len(ids) == length, "wrong final length")
        records.append(dict(source_index=i, source_id=row["_id"], original_tokens=n,
                            context_chars=len(row["context"]), kept_context_chars=chars,
                            token_ids_sha256=digest(pack(ids))))
        selected.append(ids)
        if len(selected) == count:
            return selected, records, dict(scanned=i+1, skipped=skipped)
    raise ValueError(f"insufficient eligible records: {len(selected)}/{count}, skips={dict(skipped)}")


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def overlaps(warm, requests):
    """Prefix diagnostics only. A shared page held k times can save k-1 copies."""
    ordered = sorted(requests)
    all_rows = warm + requests
    adjacent = [lcp(a, b) for a, b in zip(ordered, ordered[1:])]
    warm_depths = [max((lcp(row, w) for w in warm), default=0) for row in requests]
    peers = [max((lcp(row, other) for j, other in enumerate(requests) if i != j), default=0)
             for i, row in enumerate(requests)]
    return dict(common_all=lcp(min(all_rows), max(all_rows)),
                common_timed=lcp(ordered[0], ordered[-1]),
                timed_nearest_peer_histogram=Counter(peers),
                timed_best_warmup_histogram=Counter(warm_depths),
                timed_distinct_prompts=len({digest(pack(p)) for p in requests}),
                ideal_duplicate_timed_rows={page: sum(d // page * page for d in adjacent)
                                            for page in (128, 896)})


def store_private(directory, packet, records, summary):
    directory.mkdir(mode=0o700, exist_ok=False)
    require(os.name != "posix" or (directory.stat().st_mode & 0o077) == 0, "private directory")
    for name, obj in (("frozen.json", packet), ("selection.json", records)):
        raw = pack(obj)
        with open(directory / name, "xb", opener=private_open) as out:
            out.write(raw)
        summary[name + "_sha256"] = digest(raw)
    with open(directory / "summary.json", "xb", opener=private_open) as out:
        out.write(pack(summary) + b"\n")


def private_open(name, flags):
    return os.open(name, flags, 0o600)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--prefix-longbench", type=Path, help="optionally verify the staged template")
    p.add_argument("--output", type=Path, required=True, help="NEW private directory")
    args = p.parse_args()
    require(not args.output.exists(), "output exists")
    layout = template(args.prefix_longbench)
    source = args.data.read_bytes()
    require(digest(source) == DATA_SHA, "unexpected public data")
    rows = json.loads(source)
    del source
    require(len(rows) == len({row["_id"] for row in rows}) == 503, "expected 503 distinct records")
    import tokenizers
    raw = args.tokenizer.read_bytes()
    require(digest(raw) == TOKENIZER_SHA, "unexpected Qwen3.8 tokenizer")
    tok = tokenizers.Tokenizer.from_str(raw.decode("utf-8"))
    tok.no_truncation()
    tok.no_padding()
    prompts, records, stats = select(rows, tok, layout)
    warm, req = prompts[:WARM], prompts[WARM:]
    overlap = overlaps(warm, req)
    packet = dict(warmup=warm, requests=req, prefix_tokens=overlap["common_all"],
                  input_tokens=LENGTH, output_tokens=OUTPUT)
    summary = dict(schema="natural-q64/v1", scope="performance_only_context_prefix",
                   source_sha256=DATA_SHA, tokenizer_sha256=TOKENIZER_SHA,
                   tokenizers=tokenizers.__version__, script_sha256=digest(Path(__file__).read_bytes()),
                   template_sha256=digest(layout.encode()), warmup=WARM, measured=BATCH,
                   input_tokens=LENGTH, output_tokens=OUTPUT, overlap=overlap, selection=stats,
                   native_apc_measured=False)
    store_private(args.output, packet, records, summary)
    print(pack(summary).decode())


if __name__ == "__main__":
    main()
