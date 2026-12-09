"""Freeze untruncated AIS-ruler prompts from exact historical dataset bytes.

No dataset or generated manifest belongs in Git. Preparing a manifest does not
authorize or launch full task evaluation before the performance gate passes.
"""

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

from hypic_historical_scoring import DATASETS, EVALUATOR_SHA256, historical_evaluator
from make_hypic_task_manifest import MODEL_REVISION, TOKENIZER_FILES
from validate_tp4_hypic import SOURCE_REFS, read_quality


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def tokenize_case(tokenizer, dataset, sample, ordinal):
    ruler = historical_evaluator()
    content, expected = ruler.build_case(dataset, sample)
    messages = [{"role": "user", "content": content}]
    options = {"add_generation_prompt": True, "enable_thinking": False}
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, **options)
    templated = tokenizer.apply_chat_template(messages, tokenize=True, **options)
    # The pinned image's TokenizersBackend returns BatchEncoding by default;
    # older tokenizer interfaces return the token list directly. Bind the real
    # input_ids in either case, then independently compare text tokenization.
    prompt = templated["input_ids"] if isinstance(templated, Mapping) else templated
    if not isinstance(prompt, list) or not prompt or any(type(token) is not int for token in prompt):
        raise ValueError("a single original chat request must produce a flat integer token list")
    tokenized = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if tokenized["input_ids"] != prompt or rendered.count(content) != 1:
        raise ValueError("offset tokenization differs from the original chat-template token IDs")
    # Locate the source field through the pinned template, not by guessing a
    # token ID or finding a repeated question/context substring in the prompt.
    field = "context" if dataset == "longbenchv2" else "question"
    template = ruler.LONGBENCH_PROMPT if dataset == "longbenchv2" else ruler.GSM8K_PROMPT
    prefix = template.split("{" + field + "}", 1)[0]
    if not content.startswith(prefix) or not isinstance(sample[field], str) or not sample[field]:
        raise ValueError("source field does not occupy its pinned AIS prompt position")
    begin = rendered.index(content) + len(prefix)
    end = begin + len(sample[field])
    if rendered[begin:end] != sample[field]:
        raise ValueError("prepared source field differs from the original sample")
    body_rows = [i for i, (left, right) in enumerate(tokenized["offset_mapping"])
                 if begin <= left < right <= end]
    if not body_rows or body_rows != list(range(body_rows[0], body_rows[-1] + 1)):
        raise ValueError("the source field has no contiguous contained token range")
    body_rows = body_rows[:16384]
    start, length = body_rows[0], len(body_rows)
    if start < 1 or length <= 8 or start + length >= len(prompt):
        raise ValueError("an unchanged prompt must retain an interior body beyond seam8")
    newline = tokenizer.encode("\n", add_special_tokens=False)
    if len(newline) != 1:
        raise ValueError("the frozen Qwen tokenizer must encode newline as one token")
    # Only the body slice is served at position zero during cache construction.
    # This artificial envelope demonstrates a different offset and is never
    # used as a scored prompt, preserving the original AIS task token IDs.
    prime = prompt[:start] + newline + prompt[start:]
    body = prompt[start:start + length]
    return {
        "dataset": dataset, "expected": expected, "prompt_token_ids": prompt,
        "segment_start": start, "segment_length": length,
        "prime_token_ids": prime, "prime_segment_start": start + 1,
        "prompt_token_ids_sha256": digest(encode(prompt)), "segment_sha256": digest(encode(body)),
        "official_row_sha256": digest(encode(sample)), "source_ordinal": ordinal,
        "original_sample_id": str(sample.get("_id", f"{dataset}-{ordinal:04d}")),
        "ais_user_content_sha256": digest(content.encode("utf-8")),
        "source_field": field, "source_field_sha256": digest(sample[field].encode("utf-8")),
    }


def make_manifest(args):
    contract = DATASETS[args.dataset]
    raw = args.dataset_file.read_bytes()
    if digest(raw) != contract["source_sha256"]:
        raise ValueError("dataset bytes differ from the historical source; no inferred subset is accepted")
    ruler = historical_evaluator()
    samples = ruler.load_samples(args.dataset, args.dataset_file)
    if len(samples) != contract["samples"]:
        raise ValueError("historical source sample count differs")
    identities = {name: digest((args.model_root / name).read_bytes()) for name in TOKENIZER_FILES}
    if identities != TOKENIZER_FILES:
        raise ValueError("model tokenizer or chat template differs from the pinned Qwen3.6 files")
    if args.limit is not None and not 1 <= args.limit < len(samples):
        raise ValueError("a bounded limit must be smaller than the complete source")
    repetitions = args.repetition if args.repetition is not None else [0, 1, 2]
    if len(set(repetitions)) != len(repetitions):
        raise ValueError("repetition IDs must be distinct")
    repetitions = sorted(repetitions)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_root, local_files_only=True, trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ValueError("a fast tokenizer is required for original-prompt offset verification")
    selected = samples[:args.limit] if args.limit else samples
    originals = [tokenize_case(tokenizer, args.dataset, sample, ordinal)
                 for ordinal, sample in enumerate(selected)]
    cases = []
    for repetition in repetitions:
        for original in originals:
            cases.append({**original, "id": f"{args.dataset}-r{repetition}-{original['source_ordinal']:04d}",
                          "repetition": repetition})
    minimum_context = max(len(row["prompt_token_ids"]) for row in cases) + 1024
    scorer = "ais-" + args.dataset
    full = len(selected) == contract["samples"] and repetitions == [0, 1, 2]
    return {
        "schema": "hypic-quality/v1", "scope": "prepared_task_split" if full else "bounded_smoke",
        "model": "qwen36-27b", "model_revision": MODEL_REVISION, "tokenizer_revision": MODEL_REVISION,
        "normal_eos": True, "thinking": False, "max_tokens": 1024,
        "datasets": {args.dataset: {
            "revision": "sha256:" + contract["source_sha256"], "split": "historical-full-source",
            "scorer": scorer, "stop": contract["stop"], "evaluator_sha256": EVALUATOR_SHA256,
            "source_count": len(samples), "selected_count": len(selected), "repetitions": repetitions,
            "scored_count": len(cases), "scorer_reference": SOURCE_REFS[scorer],
            "scorer_sha256": digest(Path(__file__).with_name("validate_tp4_hypic.py").read_bytes()),
        }},
        "prompt_identity": {
            "protocol": "historical-AIS-exact-user-text-Qwen36-no-thinking-chat/v1",
            "builder_sha256": digest(Path(__file__).read_bytes()),
            "historical_evaluator_sha256": EVALUATOR_SHA256,
            "dataset_sha256": digest(raw), "dataset_bytes": len(raw),
            "tokenizer_files_sha256": identities, "seam_width": 8,
            "minimum_context": minimum_context, "score_uses_unmodified_original_ids": True,
            "prompt_truncation": "none", "cached_body_maximum_tokens": 16384,
            "cached_body": "contained original context/question token slice, no scored prompt edits",
            "priming": "serve only the exact body token slice at position zero",
            "task_protocol_alignment": "AIS prompt/scorer/stop/cap matched; actual all-hot worker qualification separate",
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--dataset-file", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="bounded original prefix only; not a full-quality result")
    parser.add_argument("--repetition", type=int, choices=(0, 1, 2), action="append",
                        help="select a repetition ID; omit to preserve all three historical repetitions")
    args = parser.parse_args()
    manifest = make_manifest(args)
    with args.output.open("xb") as file:
        file.write(encode(manifest) + b"\n")
    checked, identity = read_quality(args.output)
    print(json.dumps({"scope": checked["scope"], "cases": len(checked["cases"]), "sha256": identity,
                      "minimum_context": checked["prompt_identity"]["minimum_context"],
                      "full_task_quality_has_not_been_launched": True}))


if __name__ == "__main__":
    main()
