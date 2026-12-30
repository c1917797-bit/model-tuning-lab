"""Physical query_rewrite rows shared by the default checks and benchmark planner."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/query_rewrite/query_rewrite.jsonl"
SHA256 = "a7a1c93be3a64843d2a4e316f39fbe1bd2c9d4bc7b8bb28776d121e0154b056e"
WIDTHS = (1, 5, 8, 16)
ROWS = 357
COMMON = 320
SCHEMA = "switch-rewrite-plan/v1"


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


# Keep the first inventory independent of the optimizer and its numeric packages.
# The same canonical JSON encoding as switch_trial.digest pins the plan and line IDs.
def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _unique(items):
    result = dict(items)
    if len(items) != len(result):
        raise ValueError("duplicate JSON field")
    return result


def corpus(path=DATA):
    """Preserve CRLF input identity, raw ChatML, repeated questions and physical line numbers."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("query_rewrite file SHA256 mismatch")
    lines = raw.splitlines()
    if len(lines) != ROWS:
        raise ValueError("unexpected query_rewrite length")
    prompts = {}
    for i, line in enumerate(lines, start=1):
        row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
        text = row["question"]
        if not (
            set(row) == {"question", "answer"}
            and row["answer"] == ""
            and text.startswith("<|im_start|>system")
            and text.endswith("<|im_start|>assistant")
        ):
            raise ValueError("unexpected ChatML record or label")
        prompts[_digest([SHA256, i])] = text
    return prompts


def _workload(prompts):
    primary, tail = schedule(prompts)
    return dict(
        schema=SCHEMA,
        workload="query_rewrite",
        dataset_sha256=SHA256,
        prompts={k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in prompts.items()},
        batches=primary,
        coverage=tail,
        prompt_format="raw_chatml",
        apply_chat_template=False,
        add_special_tokens=False,
        prefix_cache=False,
        arrival_mode="fixed_batch",
        temperature=0,
        seed=0,
        ignore_eos=False,
        quality_reference=False,
        deployment_permitted=False,
        device_requested=False,
    )


def empty_matrix():
    return [
        dict(
            batch=width,
            required_main=COMMON,
            required_tail=ROWS - COMMON,
            padding=-(ROWS - COMMON) % width,
            new_native=dict(status="unmeasured"),
            old_best=dict(status="unmeasured"),
        )
        for width in WIDTHS
    ]


def inspect(path=DATA):
    prompts = corpus(path)
    design = _workload(prompts)
    return dict(
        workload=design["workload"],
        dataset_sha256=SHA256,
        workload_sha256=_digest(design),
        rows=len(prompts),
        distinct=len(set(prompts.values())),
        answer_labels=0,
        engine_rank_steps_required=True,
        prompt_format=design["prompt_format"],
        prefix_cache=False,
        timing_measured=False,
        fixed_batch_matrix=empty_matrix(),
        device_requested=False,
        deployment_permitted=False,
        batches=[
            dict(
                batch=c["batch"],
                main_requests=COMMON,
                main_batches=len(c["groups"]),
                coverage_requests=ROWS - COMMON,
                coverage_batches=len(t["groups"]),
                padding=t["padding"],
                all_requests=ROWS,
            )
            for c, t in zip(design["batches"], design["coverage"])
        ],
    )
