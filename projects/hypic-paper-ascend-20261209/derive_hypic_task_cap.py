"""Derive a fresh task manifest without changing any frozen case or token ID."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--max-tokens", type=int, choices=(1024, 2048), required=True)
    parser.add_argument("--scorer", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if sha(raw) != args.expected_source_sha256:
        raise ValueError("frozen input manifest byte identity differs")
    manifest = json.loads(raw)
    if (manifest["schema"] != "hypic-quality/v1" or manifest["thinking"] is not False
            or manifest["normal_eos"] is not True or manifest["model"] != "qwen36"):
        raise ValueError("source is not the expected frozen task protocol")
    frozen_cases = json.dumps(manifest["cases"], sort_keys=True, separators=(",", ":")).encode()
    manifest["model"] = "qwen36-27b"
    original_cap = manifest["max_tokens"]
    manifest["max_tokens"] = args.max_tokens
    manifest["prompt_identity"]["minimum_context"] = max(
        len(case["prompt_token_ids"]) for case in manifest["cases"]
    ) + args.max_tokens
    scorer_hash = sha(args.scorer.read_bytes())
    for name, dataset in manifest["datasets"].items():
        if dataset["selected_count"] != sum(case["dataset"] == name for case in manifest["cases"]):
            raise ValueError("frozen selected count differs from actual cases")
        dataset["previous_scorer_sha256"] = dataset.get("scorer_sha256")
        dataset["scorer_sha256"] = scorer_hash
    manifest["derivation"] = {
        "source_manifest_sha256": sha(raw),
        "source_output_cap": original_cap,
        "output_cap": args.max_tokens,
        "source_served_alias": "qwen36",
        "served_alias": "qwen36-27b",
        "ordered_full_case_objects_sha256": sha(frozen_cases),
        "case_objects_and_token_ids_unchanged": True,
        "historical_hypic_prompt_equivalence": "not_established",
        "prior_generated_outputs_reused": False,
    }
    if frozen_cases != json.dumps(manifest["cases"], sort_keys=True, separators=(",", ":")).encode():
        raise RuntimeError("derivation changed a frozen case")
    encoded = (json.dumps(manifest, indent=2) + "\n").encode()
    with args.destination.open("xb") as output:
        output.write(encoded)
    print(json.dumps({"path": str(args.destination), "sha256": sha(encoded),
                      "cases": len(manifest["cases"]), "max_tokens": args.max_tokens,
                      "minimum_context": manifest["prompt_identity"]["minimum_context"],
                      "case_objects_sha256": sha(frozen_cases), "scorer_sha256": scorer_hash}))


if __name__ == "__main__":
    main()