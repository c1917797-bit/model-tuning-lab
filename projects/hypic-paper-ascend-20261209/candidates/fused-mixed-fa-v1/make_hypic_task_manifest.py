"""Prepare validator-ready GSM8K cases from the frozen Qwen3.6 test assets."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from validate_tp4_hypic import SOURCE_REFS, extract_answer, read_quality


MODEL_REVISION = "c53c4820996523bb6413f1002e24c5dfb0bad548"
ASSET_MANIFEST_SHA = "57acbed28ec9e9a8ca617a51729e36cab03e8fa6049306fff424037380cd0bbf"
PROMPT_PROTOCOL = "original-Qwen-zero-shot-chat-token-list-format-restored/v012"
BASE_PROTOCOL = "three-task-chat-no-thinking-generative2048-boundary-trim/v011"
SCORER = "gsm8k-marker"
DATASET = "gsm8k"
COUNT = 1319
MAX_TOKENS = 2048
SEAM = 8
USER_OPEN = [248045, 846, 198]
USER_CLOSE = 248046
INSTRUCTION = [198, 5423, 279, 1534, 4087, 303, 279, 3443, 25435, 361, 3946, 13867]
ASSISTANT_SUFFIX = [198, 248045, 74455, 198, 248068, 271, 248069, 271]
ORIGINAL = "frozen-qwen36/GSM8K.original-prompts.json"
BASE = "frozen-qwen36/GSM8K.rows.json"
GOLD = "official/gsm8k/test.jsonl"
TOKENIZER_FILES = {
    "chat_template.jinja": "e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259",
    "config.json": "69db4eb7196bc8190813231b3018ca05d8c2e3abc7b1af19d55c157af44a9d9c",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "5186f0defcd7f232382c7f0aebcd2252d073bb921ab240e407b7ae8745d2b29b",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def load_assets(root):
    raw = (root / "PUBLIC_ASSETS.json").read_bytes()
    if digest(raw) != ASSET_MANIFEST_SHA:
        raise ValueError("the public asset manifest differs from the frozen Qwen3.6 manifest")
    manifest = json.loads(raw)["files"]
    sources = {}
    payloads = {}
    for name in (ORIGINAL, BASE, GOLD):
        source = (root / name).read_bytes()
        identity = {"bytes": len(source), "sha256": digest(source)}
        if identity != manifest[name]:
            raise ValueError(f"{name} differs from its frozen byte identity")
        sources[name], payloads[name] = identity, source
    gold = [json.loads(line) for line in payloads[GOLD].splitlines()]
    original, base = json.loads(payloads[ORIGINAL]), json.loads(payloads[BASE])
    if len(original) != COUNT or len(base) != COUNT or len(gold) != COUNT:
        raise ValueError("the three sources must each contain the full original GSM8K test split")
    return original, base, gold, sources


def task_cases(original, base, gold):
    for ordinal, (row, old, public) in enumerate(zip(original, base, gold)):
        case_id = f"gsm8k-test-{ordinal:04d}"
        if (row["id"] != case_id or old["id"] != case_id or old["gold_row"] != public
                or set(public) != {"question", "answer"} or old["render_protocol"] != BASE_PROTOCOL):
            raise ValueError(f"official question, gold or row order differs for {case_id}")
        old_ids, prompt = old["prompt_token_ids"], row["prompt_token_ids"]
        if (old_ids[:len(USER_OPEN)] != USER_OPEN or old_ids[-len(ASSISTANT_SUFFIX):] != ASSISTANT_SUFFIX
                or old_ids.count(USER_CLOSE) != 1):
            raise ValueError(f"frozen text-only no-thinking chat boundaries differ for {case_id}")
        end = old_ids.index(USER_CLOSE)
        if prompt != old_ids[:end] + INSTRUCTION + old_ids[end:]:
            raise ValueError(f"original v012 prompt cannot be joined to v011 and its format instruction for {case_id}")
        start = len(USER_OPEN)
        body = prompt[start:end]
        if len(body) <= SEAM:
            raise ValueError(f"the original question has no body after the published seam for {case_id}")
        expected = extract_answer(SCORER, public["answer"])
        if expected is None or re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", expected) is None:
            raise ValueError(f"missing official GSM8K numeric marker for {case_id}")
        # The envelope demonstrates a second span offset. The validator sends
        # only the isolated slice, so the extra newline never enters either
        # scored request or its actual cache warmup.
        prime = prompt[:start] + [USER_OPEN[-1]] + prompt[start:]
        yield {
            "id": case_id, "dataset": DATASET, "expected": expected,
            "prompt_token_ids": prompt, "segment_start": start, "segment_length": len(body),
            "prime_token_ids": prime, "prime_segment_start": start + 1,
            "prompt_token_ids_sha256": digest(encode(prompt)),
            "segment_sha256": digest(encode(body)),
            "official_question_sha256": digest(public["question"].encode("utf-8")),
            "official_answer_sha256": digest(public["answer"].encode("utf-8")),
            "source_row_sha256": old["source_row_sha256"],
        }


def make_manifest(asset_root, model_root, model, limit=None, case_ids=None, max_tokens=MAX_TOKENS):
    if max_tokens not in (1024, 2048):
        raise ValueError("choose an explicit historical1024 or generative2048 output cap")
    tokenizer = {name: digest((model_root / name).read_bytes()) for name in TOKENIZER_FILES}
    if tokenizer != TOKENIZER_FILES:
        raise ValueError("the model files differ from the frozen Qwen3.6 tokenizer and chat template")
    original, base, gold, sources = load_assets(asset_root)
    all_cases = list(task_cases(original, base, gold))
    if limit is not None:
        if not 1 <= limit < COUNT:
            raise ValueError(f"--limit must be between 1 and {COUNT - 1}; omit it for the full split")
        cases = all_cases[:limit]
    elif case_ids:
        selected = set(case_ids)
        cases = [case for case in all_cases if case["id"] in selected]
        if len(cases) != len(case_ids):
            raise ValueError("--case-id must select distinct, existing original GSM8K IDs")
    else:
        cases = all_cases
    full = len(cases) == COUNT
    scorer_file = Path(__file__).with_name("validate_tp4_hypic.py")
    return {
        "schema": "hypic-quality/v1",
        "scope": "prepared_task_split" if full else "bounded_smoke",
        "model": model, "model_revision": MODEL_REVISION, "tokenizer_revision": MODEL_REVISION,
        "normal_eos": True, "thinking": False, "max_tokens": max_tokens,
        "datasets": {DATASET: {
            "revision": "sha256:" + sources[GOLD]["sha256"], "split": "test", "scorer": SCORER,
            "source_count": COUNT, "selected_count": len(cases),
            "scorer_reference": SOURCE_REFS[SCORER], "scorer_sha256": digest(scorer_file.read_bytes()),
        }},
        "prompt_identity": {
            "protocol": PROMPT_PROTOCOL, "asset_manifest_sha256": ASSET_MANIFEST_SHA,
            "assets": sources, "tokenizer_files_sha256": tokenizer, "seam_width": SEAM,
            "minimum_context": max(len(case["prompt_token_ids"]) for case in cases) + max_tokens,
            "score_uses_unmodified_original_ids": True,
            "priming": "serve only the question slice of prime_token_ids at model position zero",
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True, help="directory containing PUBLIC_ASSETS.json")
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model", default="qwen36-27b", help="served model name")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, choices=(1024, 2048), default=MAX_TOKENS)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="select the first N original rows for a bounded smoke")
    selection.add_argument("--case-id", action="append", help="select an original case ID, repeatable")
    args = parser.parse_args()
    result = make_manifest(args.asset_root, args.model_root, args.model, args.limit, args.case_id, args.max_tokens)
    with args.output.open("xb") as file:
        file.write(encode(result) + b"\n")
    checked, sha256 = read_quality(args.output)
    print(json.dumps({"scope": checked["scope"], "cases": len(checked["cases"]), "sha256": sha256,
                      "minimum_context": checked["prompt_identity"]["minimum_context"]}))


if __name__ == "__main__":
    main()
