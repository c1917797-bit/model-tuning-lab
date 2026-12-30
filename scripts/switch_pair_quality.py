"""Private, bounded token probes for two local causal decoders with the same vocabulary."""

import json
from pathlib import Path

import switch_checkpoint as checkpoint
from switch_quality_pairs import compare
from switch_trial import digest, require

ARMS = ("old_native", "new_native", "new_last")
OUTPUT = 4


def probes(manifests, root, samples=None):
    """Use physical token IDs, never invent a label from either decoder's prediction."""
    src, dst = (manifests[k] for k in ("source", "target"))
    require(
        src["tokenizer_bundle_sha256"] == dst["tokenizer_bundle_sha256"],
        "need separately reviewed tokenizer references",
    )
    files, _ = checkpoint._read(Path(root))
    cfg = files["config.json"]
    tokens, ids = checkpoint._tokenizer(files, cfg.get("text_config", cfg), dst["vocab_size"])
    require(
        all(
            tokens["vocabulary_sha256"] == entry["vocabulary_sha256"]
            for entry in manifests.values()
        ),
        "different probe vocabulary",
    )
    limit = min(64, min(m["max_position_embeddings"] for m in manifests.values()) - OUTPUT)
    require(limit >= 3, "probe context too small")
    if samples is None:
        vocab = sorted(ids)
        return [
            dict(
                category="synthetic",
                input_ids=[vocab[(i * i + 7 * i + n) % len(vocab)] for i in range(n)],
            )
            for n in (min(5, limit - 1), min(17, limit))
        ]
    path = Path(samples)
    require(path.is_file() and path.stat().st_size <= 65536, "need a short local JSONL suite")
    rows = [
        json.loads(line, object_pairs_hook=checkpoint._unique)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
    ]
    require(2 <= len(rows) <= 16, "expected 2 to 16 labeled probes")
    seen = set()
    for row in rows:
        require(
            type(row) is dict
            and row.keys() == {"category", "input_ids", "expected_ids"}
            and type(row["category"]) is str
            and 0 < len(row["category"]) <= 64
            and row["category"].strip() == row["category"]
            and type(row["input_ids"]) is list
            and 2 <= len(row["input_ids"]) <= limit
            and type(row["expected_ids"]) is list
            and len(row["expected_ids"]) == OUTPUT
            and all(
                type(t) is int and t in ids for k in ("input_ids", "expected_ids") for t in row[k]
            )
            and digest(row["input_ids"]) not in seen,
            "invalid or repeated token probe",
        )
        seen.add(digest(row["input_ids"]))
    return rows


def _uncached(model, tokens, keep):
    import torch

    ids = torch.tensor([tokens], dtype=torch.long, device="cpu")
    with torch.inference_mode():
        for _ in range(OUTPUT):
            out = model(input_ids=ids, use_cache=False, logits_to_keep=keep)
            require(
                out.logits.shape == (1, keep or ids.shape[1], model.config.vocab_size)
                and torch.isfinite(out.logits).all().item(),
                "invalid full-prefix logits",
            )
            ids = torch.cat([ids, out.logits[:, -1].argmax(-1, keepdim=True)], dim=-1)
    return digest(ids[0, -OUTPUT:].tolist())


def evaluate(old, new, rows):
    """Recompute every prediction without a cache, separately from the timed path."""
    labeled = "expected_ids" in rows[0]
    rounds = []
    for _ in range(3 if labeled else 1):
        rounds.append(
            [
                {
                    arm: _uncached(
                        old if arm == "old_native" else new,
                        row["input_ids"],
                        int(arm == "new_last"),
                    )
                    for arm in ARMS
                }
                for row in rows
            ]
        )
    return summarize(rows, rounds)


def summarize(rows, rounds):
    labeled = "expected_ids" in rows[0]
    require(
        len(rounds) == (3 if labeled else 1)
        and all(len(r) == len(rows) and all(set(x) == set(ARMS) for x in r) for r in rounds),
        "missing independent probes",
    )
    reasons = []
    if any(r != rounds[0] for r in rounds):
        reasons.append("unstable_outputs")
    if any(x["new_native"] != x["new_last"] for r in rounds for x in r):
        reasons.append("optimized_output_drift")
    paired = {}
    if labeled:
        contract = [dict(id=digest(row), category=row["category"]) for row in rows]
        gate = dict(accuracy_bp=0, truncation_bp=0)
        gates = dict(overall=gate, categories={row["category"]: gate for row in rows})

        def arm(name):
            return [
                [
                    dict(
                        id=digest(row),
                        correct=result[name] == digest(row["expected_ids"]),
                        truncated=False,
                    )
                    for row, result in zip(rows, r)
                ]
                for r in rounds
            ]

        for left, right in (("old_native", "new_native"), ("new_native", "new_last")):
            key = left + "_to_" + right
            result = compare(contract, arm(left), arm(right), gates)
            paired[key] = result
            if result["verdict"] != "within_limits" or result["overall"]["accuracy"]["losses"]:
                reasons.append(key + "_regression")
        if not paired["old_native_to_new_native"]["overall"]["accuracy"]["candidate"]["count"]:
            reasons.append("no_correct_target_answer")
    return dict(
        passed=not reasons,
        reasons=reasons,
        answers=rounds[0],
        mode="four_token_exact" if labeled else "unlabeled_cpu_consistency",
        independent_rounds=len(rounds),
        pairs=paired,
        quality_evidence=False,
        service_quality_verified=False,
    )
