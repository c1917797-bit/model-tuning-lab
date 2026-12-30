"""Physical query_rewrite rows shared by the default checks and benchmark planner."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/query_rewrite/query_rewrite.jsonl"
SHA256 = "a7a1c93be3a64843d2a4e316f39fbe1bd2c9d4bc7b8bb28776d121e0154b056e"
WIDTHS = (1, 5, 8, 16)
ROWS = 357
COMMON = 320


def check_token_bindings(prompts, requests):
    """Check one tokenizer across the entire corpus, including the supplemental rows."""
    if requests.keys() != prompts.keys():
        raise ValueError("incomplete prompt coverage")
    encoded, decoded = {}, {}
    for key, prompt in prompts.items():
        row = requests[key]
        count, ids = row["input_tokens"], row.get("input_ids_sha256")
        if encoded.setdefault(prompt, (count, ids)) != (count, ids):
            raise ValueError("duplicate prompt token drift")
        # Capacity-only estimates can have lengths without sequences. Equal lengths
        # alone say nothing about identity. A reversible sequence has one decoding.
        if ids is not None and decoded.setdefault(ids, (prompt, count)) != (prompt, count):
            raise ValueError("token sequence reused for a different prompt or length")


def schedule(row_ids):
    """Keep ordered line identities, including equal prompts with different line numbers."""
    keys = list(row_ids)
    if len(keys) != ROWS or len(set(keys)) != ROWS:
        raise ValueError("need every distinct physical query_rewrite row")
    primary, coverage = [], []
    for n in WIDTHS:
        if COMMON % n:
            raise ValueError("primary rows must form full batches")
        main = [keys[j : j + n] for j in range(0, COMMON, n)]
        pad = -(ROWS - COMMON) % n
        remainder = keys[COMMON:] + keys[:pad]
        primary.append(dict(batch=n, groups=main))
        coverage.append(
            dict(
                batch=n,
                groups=[remainder[j : j + n] for j in range(0, len(remainder), n)],
                padding=pad,
            )
        )
    return primary, coverage
