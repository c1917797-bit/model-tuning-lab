"""Recover the historical 127-row file only if its exact archived SHA matches."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path


PUBLIC_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
HISTORICAL_SHA256 = "cdaa9e98deaefbba86f5eadeb287dd2ae90ed8f33313587dc547218b770fa39a"
FIELDS = ("_id", "domain", "sub_domain", "difficulty", "length", "question",
          "choice_A", "choice_B", "choice_C", "choice_D", "answer", "context")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def recover(source, destination):
    raw = source.read_bytes()
    if sha(raw) != PUBLIC_SHA256:
        raise ValueError("public input differs from its pinned LFS identity")
    rows = json.loads(raw)
    if len(rows) != 503 or len({row["_id"] for row in rows}) != 503:
        raise ValueError("public source does not contain 503 distinct cases")
    del raw
    selections = {
        "length-short": [row for row in rows if row["length"] == "short"],
        "first-127-in-original-order": rows[:127],
        "last-127-in-original-order": rows[-127:],
    }
    attempts = 0
    for selection_name, selected in selections.items():
        if len(selected) != 127:
            continue
        layouts = {"original-field-order": selected}
        if all(set(row) == set(FIELDS) for row in selected):
            layouts["standard-field-order"] = [{name: row[name] for name in FIELDS} for row in selected]
        for layout_name, cases in layouts.items():
            for ascii_only, indent, sorted_keys, compact, newline, trailing in itertools.product(
                    (False, True), (None, 0, 2, 4), (False, True), (False, True),
                    ("\n", "\r\n"), (False, True)):
                text = json.dumps(cases, ensure_ascii=ascii_only, indent=indent,
                                  sort_keys=sorted_keys, separators=(",", ":") if compact else None)
                if newline != "\n":
                    text = text.replace("\n", newline)
                encoded = (text + (newline if trailing else "")).encode("utf-8")
                attempts += 1
                if sha(encoded) != HISTORICAL_SHA256:
                    continue
                with destination.open("xb") as output:
                    output.write(encoded)
                result = {
                    "status": "exact_historical_bytes_recovered", "path": str(destination),
                    "source_sha256": PUBLIC_SHA256, "historical_sha256": HISTORICAL_SHA256,
                    "cases": 127, "bytes": len(encoded), "selection": selection_name,
                    "field_layout": layout_name, "attempts": attempts,
                    "no_generated_outputs_or_scores_used": True,
                }
                print(json.dumps(result))
                return result
    result = {"status": "not_recovered", "attempts": attempts,
              "selection_sizes": {key: len(value) for key, value in selections.items()},
              "no_dataset_written": True, "historical_dataset_gate": "still_missing"}
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = recover(args.source, args.destination)
    raise SystemExit(0 if result["status"] == "exact_historical_bytes_recovered" else 2)
