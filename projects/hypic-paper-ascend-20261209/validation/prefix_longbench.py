"""Audit public LongBench v2 locally. Recover only the byte-identical historical file.

python prefix_longbench.py data.json [--tokenizer Qwen3.5-27B --destination new.json]
python prefix_longbench.py data.json --tokenizer Qwen3.5-27B --proxy new.proxy.json
python prefix_longbench.py data.json --tokenizer Qwen3.5-27B --ensemble all.json --proxy best.json
python prefix_longbench.py data.json --historical data_filtered_40k.json

Only the optional tokenizer mode needs Hugging Face tokenizers. No model loads,
network calls, scoring, or prompt truncation. Exit 2 means no exact 127 file,
even if a uniquely constrained, unverified proxy ID manifest was requested.
--ensemble retains all alternatives before the archived total length check.
--proxy writes the matching 127 IDs only if the total leaves exactly one set.
"""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time


# aef65a06, QUALITY_DATA_LOCATION_RECEIPT.json. The 127 records have one
# extra field, _input_length, absent from the full_data.json distribution.
PUBLIC = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
HISTORICAL = "cdaa9e98deaefbba86f5eadeb287dd2ae90ed8f33313587dc547218b770fa39a"

# Public IDs and historical *prompt* lengths, not observed _input_length.
# cde4c6db hypic-qwen36-e2e-2048-20261006/HANDOFF.md (index 48);
# ac44722b HOTPATH_CANARY_RESULT.md, HYPIC_R20_SERIAL_DIAGNOSTIC_PREREGISTRATION
# and HYPIC_R22_C32_LOGPROB_ORACLE_PREREGISTRATION (both 20261011).
ANCHORS = {
    0: ("66ebed525a08c7b9b35e1cb4", 24616),
    48: ("6719b96abb02136c067d4358", 39642),
    59: ("66ebb0e55a08c7b9b35ddd6a", 20414),
    64: ("66eefa2f821e116aacb2284f", 27128),
    65: ("66ebe30a5a08c7b9b35e1693", 17929),
    66: ("66ec1de5821e116aacb1adca", 15791),
    67: ("671b3d9fbb02136c067d52b2", 33779),
    68: ("66ebd22e5a08c7b9b35e0126", 18691),
    69: ("66ebca1e5a08c7b9b35df5e8", 18077),
    70: ("66ee490e821e116aacb2149c", 20431),
    71: ("6708a096bb02136c067d1789", 26856),
    72: ("66f3b843821e116aacb2e692", 33379),
    73: ("66ebe68d5a08c7b9b35e190b", 17322),
    74: ("671b3e0cbb02136c067d52e5", 33675),
    75: ("66ebd0825a08c7b9b35dfe9d", 23685),
    76: ("66f6a14dbb02136c067c2453", 36119),
    77: ("66f2b676821e116aacb2b27a", 13511),
    78: ("66f52567821e116aacb329bc", 27459),
    79: ("6704a442bb02136c067cdd91", 16830),
    80: ("66ec1db2821e116aacb1ad69", 26174),
    81: ("66ebbe4f5a08c7b9b35de533", 18895),
    82: ("66ebde0f5a08c7b9b35e1256", 21827),
    83: ("66f6bcf3bb02136c067c2703", 11166),
    84: ("66f55729821e116aacb3358b", 19881),
    85: ("66f52926821e116aacb32b5e", 34355),
    86: ("671b13f5bb02136c067d4ee3", 29113),
    87: ("66ec0f3c821e116aacb19d70", 27049),
    88: ("66f3abe6821e116aacb2e1d2", 11506),
    89: ("66ec2fde821e116aacb1bd18", 21448),
    90: ("66ebce825a08c7b9b35dfc75", 24365),
    91: ("66ec21e6821e116aacb1b2d2", 25578),
    92: ("6709d44abb02136c067d1d5d", 19314),
    93: ("66f52c6d821e116aacb32cb0", 17222),
    94: ("66ebd9895a08c7b9b35e0c7c", 38147),
    95: ("66ec25a5821e116aacb1b5d1", 14831),
    126: ("66f10d67821e116aacb268d0", 20530),
}
# Additional lengths from aef65a06 QUALITY_R16_CATALOG_CANARY_SELECTION
# and ac44722b HYPIC_R15_SOURCE_LINEAGE_PREREGISTRATION_20261010.md.
PROMPT_LENGTHS = {
    2: 25351, 3: 20277, 4: 22924, 5: 31048, 7: 24078, 8: 27585, 10: 20478,
    11: 29295, 12: 18031, 14: 36863, 16: 19182, 17: 18328, 20: 27508,
    21: 32700, 55: 10352, 6: 15683, 30: 11036, 40: 24608, 49: 16739,
    26: 25585, 50: 27771, **{i: n for i, (_, n) in ANCHORS.items()},
}
# ac44722b QUALITY_ACTIVATION_SCOPE.md, 127 measured usage.prompt_tokens.
MIN_MEDIAN_MAX = (10352, 22924, 39642)
# 550d0e8a79d14121ebdade639363385bd89eb1ee, .agents/workstreams/
# hypic-independent-20261013/R41_CRITICAL_PATH_DIAGNOSTIC_PLAN_20261026.json,
# quality_preparation.prompt_token_range. Same fixed inputs SHA as below.
PROMPT_TOTAL = 2967281
# Derived from ac44722b FINAL_EVIDENCE_DECISION.md. Equal totals over three
# repetitions and -0.775194 / +0.396825 pp imply 43 easy, 84 hard.
DIFFICULTY = {"easy": 43, "hard": 84}

# aef65a06 QUALITY_R15_RESUME_SOURCE_REVIEW_20261016.json. These bytes
# describe the later 127-prompt CPU token stream, NOT the historical dataset.
INPUTS_FILE_BYTES = 13090169
INPUTS_FILE_SHA256 = "2f61c72fe1d8b3cb7f468e670674764e89a471da8ea229d07f3c87dff3d013c0"
CHAT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Archived AIS prompt, including original spaces and missing closing quote.
PROMPT = (
    "Please read the following text and answer the questions below.\n <text> \n "
    "{context} \n </text> \n \n What is the correct answer to this question: "
    "{question} \n \n Choices: \n (A) {choice_A} \n (B) {choice_B} \n "
    "(C) {choice_C} \n (D) {choice_D} \n Let’s think step by step. Based on "
    "the above, what is the single, most likely answer choice? Format your "
    'response as follows: "The correct answer is (insert answer here)'
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pinned(path, expected, size):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f"{size}-row source differs from pinned SHA-256")
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != size or len({r["_id"] for r in rows}) != size:
        raise ValueError(f"expected {size} distinct IDs")
    return rows


def describe(rows):
    return {
        "rows": len(rows),
        "length_difficulty": {
            label: dict(Counter(r["difficulty"] for r in rows if r["length"] == label))
            for label in sorted({r["length"] for r in rows})
        },
        "ordered_ids_sha256": sha(json.dumps([r["_id"] for r in rows],
                                           separators=(",", ":")).encode()),
    }


def inspect_public(rows):
    positions = {r["_id"]: i for i, r in enumerate(rows)}
    if not all(key in positions for key, _ in ANCHORS.values()):
        raise ValueError("missing archived IDs in public source")
    indices = [positions[key] for key, _ in ANCHORS.values()]
    return {
        "public_sha256": PUBLIC, "historical_expected_sha256": HISTORICAL,
        "public": describe(rows), "known_ids": len(indices),
        "anchor_public_indices": dict(zip(ANCHORS, indices)),
        "anchors_in_source_order": indices == sorted(indices),
        "anchor_lengths": dict(Counter(rows[i]["length"] for i in indices)),
        "status": "not_recovered", "written": False,
    }


def verify_original(rows, historical):
    original = {r["_id"]: r for r in rows}
    for r in historical:
        public = {key: value for key, value in r.items() if key != "_input_length"}
        if original.get(r["_id"]) != public or type(r.get("_input_length")) is not int:
            raise ValueError("historical record does not match public content and length schema")
    if not all(historical[i]["_id"] == key for i, (key, _) in ANCHORS.items()):
        raise ValueError("historical ID order mismatch")
    return {"status": "verified_historical_file", "historical": describe(historical)}


def compatible_subsets(selected, chat, check):
    """Only original-order deletion of at most two rows. Never permute samples."""
    drops = len(selected) - 127
    if not 0 <= drops <= 2:
        return []
    ids = [r["_id"] for r in selected]
    sizes = [chat[k] for k in ids]
    valid = []
    stages = check["surviving"] = {"examined": 0, "ids": 0, "lengths": 0,
                                   "difficulty": 0, "min_median_max": 0}
    for removed in combinations(range(len(selected)), drops):
        stages["examined"] += 1
        keep = [i for i in range(len(selected)) if i not in removed]
        if any(ids[keep[i]] != key for i, (key, _) in ANCHORS.items()):
            continue
        stages["ids"] += 1
        if any(sizes[keep[i]] != n for i, n in PROMPT_LENGTHS.items()):
            continue
        stages["lengths"] += 1
        if Counter(selected[i]["difficulty"] for i in keep) != DIFFICULTY:
            continue
        stages["difficulty"] += 1
        ordered = sorted(sizes[i] for i in keep)
        if (ordered[0], ordered[63], ordered[-1]) != MIN_MEDIAN_MAX:
            continue
        stages["min_median_max"] += 1
        valid.append(removed)
    if valid and drops:
        counts = Counter(i for pair in valid for i in pair)
        check["possible_exclusions"] = [
            {"index_in_pool": i, "_id": ids[i], "chat_tokens": sizes[i],
             "difficulty": selected[i]["difficulty"], "solutions": counts[i]}
            for i in sorted(counts)
        ]
    return valid


def try_serializations(selected, omissions, destination, report, deadline):
    """Encode rows once per layout and stream exact JSON array framing per subset."""
    for indent in (2, 4, None):
        for ascii_only in (False, True):
            opener, sep, closer = ((b"[", b", ", b"]") if indent is None
                                   else (b"[\n", b",\n", b"\n]"))
            chunks = [json.dumps([r], ensure_ascii=ascii_only, indent=indent).encode()
                      [len(opener):-len(closer)] for r in selected]
            for removed in omissions:
                if time.process_time() >= deadline:
                    report["stop"] = "CPU budget reached; byte checks incomplete"
                    return False
                digest = hashlib.sha256(opener)
                first = True
                for i, block in enumerate(chunks):
                    if i in removed:
                        continue
                    if not first:
                        digest.update(sep)
                    digest.update(block)
                    first = False
                digest.update(closer)
                for newline in (False, True):
                    if newline:
                        digest.update(b"\n")
                    report["attempts"] += 1
                    if digest.hexdigest() != HISTORICAL:
                        continue
                    rows = [r for i, r in enumerate(selected) if i not in removed]
                    body = json.dumps(rows, ensure_ascii=ascii_only, indent=indent).encode()
                    if newline:
                        body += b"\n"
                    if sha(body) != HISTORICAL:
                        raise ValueError("JSON streaming and full-file hashes disagree")
                    if destination is not None:
                        with destination.open("xb") as out:
                            out.write(body)
                        report["written"] = True
                    report.update(status="exact_historical_bytes_recovered",
                                  historical=describe(rows), omitted_indices=removed,
                                  indent=indent, ensure_ascii=ascii_only, newline=newline)
                    return True
    return False


def subset_entry(keys, chat, union):
    total = sum(chat[k] for k in keys)
    return {
        "ids": keys, "excluded_from_union": [key for key in union if key not in keys],
        "ordered_ids_sha256": sha(json.dumps(keys, separators=(",", ":")).encode()),
        "chat_tokens": total, "matches_archived_prompt_total": total == PROMPT_TOTAL,
    }


def audit_alternatives(rows, solutions, chat, byte_counts, report, ensemble):
    """Keep every distinct membership. Byte gaps are diagnostics, never filters."""
    union = set().union(*solutions)
    union_ids = [r["_id"] for r in rows if r["_id"] in union]
    alternatives = []
    for keys in sorted(solutions):
        candidate = subset_entry(keys, chat, union_ids)
        if byte_counts and all(k in byte_counts for k in keys):
            size = sum(byte_counts[k] for k in keys)
            gap = INPUTS_FILE_BYTES - size
            candidate.update(compact_token_arrays_bytes=size, remaining_input_bytes=gap,
                             remaining_per_row=round(gap / len(keys), 3))
        alternatives.append(candidate)
    report["union_rows"] = len(union_ids)
    report["byte_audit"] = {
        "archived_inputs_file_bytes": INPUTS_FILE_BYTES,
        "archived_inputs_sha256": INPUTS_FILE_SHA256,
        "assumption": "One compact JSON array of integer chat token IDs per question. "
                      "Envelope and metadata unknown. No selection uses these estimates.",
        "candidates": [{k: v for k, v in c.items() if k != "ids"} for c in alternatives],
    }
    if ensemble is None or len(alternatives) < 2:
        return
    data = {
        "schema": "longbench-v2-ensemble-ids/v1", "historical_verified": False,
        "status": "ambiguous_inferred_subsets_only", "source_sha256": PUBLIC,
        "tokenizer_sha256": report.get("tokenizer_sha256"), "prompt_sha256": sha(PROMPT.encode()),
        "constraints": report["constraints"], "scope": report["tokenized_scope"],
        "union_ids": union_ids, "candidates": alternatives,
        "byte_audit": {k: v for k, v in report["byte_audit"].items() if k != "candidates"},
    }
    payload = (json.dumps(data, indent=2) + "\n").encode()
    with ensemble.open("xb") as output:
        output.write(payload)
    report.update(ensemble_written=True, ensemble_sha256=sha(payload))


def recover(rows, token_count, destination, report, all_lengths=False, proxy=None,
            ensemble=None, tokenize=None):
    """Lengths and IDs screen candidates. Only the original byte hash can accept one."""
    deadline = time.process_time() + 260
    report.update(attempts=0, candidates={}, proxy_written=False, ensemble_written=False)
    if not report["anchors_in_source_order"]:
        report["stop"] = "anchor order contradicts original-order filtering"
        return
    by_id = {r["_id"]: r for r in rows}
    counts, byte_counts = {}, {}

    def ais_length(row):
        key = row["_id"]
        if key not in counts:
            if time.process_time() >= deadline:
                raise TimeoutError("CPU budget reached during tokenization")
            prompt = PROMPT.format(**row)
            counts[key] = token_count(prompt)
        return counts[key]

    offsets = []
    for i in (0, 59, 126):
        key, expected = ANCHORS[i]
        offsets.append(expected - ais_length(by_id[key]))
    report["chat_offsets_0_59_126"] = offsets
    offset = offsets[0]
    if len(set(offsets)) != 1 or not 0 <= offset <= 128:
        report["stop"] = "inconsistent AIS prompt length offsets"
        return
    mismatches = [i for i, (key, n) in ANCHORS.items() if ais_length(by_id[key]) + offset != n]
    if mismatches:
        report.update(stop="ID-bound prompt lengths differ", mismatched_indices=mismatches)
        return
    pool = [r for r in rows if all_lengths or r["length"] in report["anchor_lengths"]]
    report["tokenized_scope"] = describe(pool)
    chat = {r["_id"]: ais_length(r) + offset for r in pool}

    def context_length(row):
        if time.process_time() >= deadline:
            raise TimeoutError("CPU budget reached during tokenization")
        return token_count(row["context"])

    seen, solutions, batches = set(), set(), []
    for method, lengths in (
        ("ais_chat", [chat[r["_id"]] for r in pool]),
        ("ais_text", [ais_length(r) for r in pool]),
        ("context", [context_length(r) for r in pool]),
    ):
        rank = sorted(lengths)
        info = report["candidates"][method] = {"lengths_127_128": rank[126:128]}
        caps = [40000, 40960]
        if len(rank) >= 127:
            caps.append(rank[126])
        for cap in dict.fromkeys(caps):
            selected = [dict(r, _input_length=n) for r, n in zip(pool, lengths) if n <= cap]
            check = info[cap] = {"rows": len(selected)}
            if len(selected) != 127 and not (cap == 40000 and len(selected) in (128, 129)):
                continue
            check.update(difficulty=dict(Counter(r["difficulty"] for r in selected)))
            signature = tuple((r["_id"], r["_input_length"]) for r in selected)
            if signature in seen:
                check["duplicate_pool"] = True
                continue
            seen.add(signature)
            omissions = compatible_subsets(selected, chat, check)
            for pair in omissions:
                solutions.add(tuple(key for i, (key, _) in enumerate(signature) if i not in pair))
            if omissions:
                batches.append((method, cap, selected, omissions))
    report["distinct_ordered_subsets"] = len(solutions)
    matches = [keys for keys in solutions if sum(chat[k] for k in keys) == PROMPT_TOTAL]
    report["matching_prompt_total"] = len(matches)
    report["constraints"] = {"ids": len(ANCHORS), "prompt_lengths": len(PROMPT_LENGTHS),
                             "difficulty": DIFFICULTY, "min_median_max": MIN_MEDIAN_MAX,
                             "archived_prompt_total": PROMPT_TOTAL,
                             "archived_inputs_sha256": INPUTS_FILE_SHA256}
    for method, cap, selected, omissions in batches:
        if try_serializations(selected, omissions, destination, report, deadline):
            report.update(input_length_method=method, matching_upper_bound=cap)
            return
        if "stop" in report:
            return
    if len(matches) == 1:
        keys = matches[0]
        proxy_entry = subset_entry(keys, chat, keys)
        report["proxy_ordered_ids_sha256"] = proxy_entry["ordered_ids_sha256"]
        report["excluded_from_alternative_union"] = sorted(set().union(*solutions).difference(keys))
    if len(matches) == 1 and proxy is not None:
        manifest = {
            "schema": "longbench-v2-ensemble-ids/v1", "historical_verified": False,
            "status": "inferred_proxy_only", "source_sha256": PUBLIC,
            "tokenizer_sha256": report.get("tokenizer_sha256"),
            "prompt_sha256": sha(PROMPT.encode()), "constraints": report["constraints"],
            "scope": report["tokenized_scope"], "ordered_public_ids": keys,
            "union_ids": keys, "candidates": [proxy_entry],
            "prior_subsets": len(solutions),
            "excluded_from_alternative_union": report["excluded_from_alternative_union"],
        }
        data = (json.dumps(manifest, indent=2) + "\n").encode()
        with proxy.open("xb") as output:
            output.write(data)
        report.update(proxy_written=True, proxy_sha256=sha(data))
    if solutions and (tokenize is not None or ensemble is not None):
        if tokenize is not None:
            for key in sorted(set().union(*solutions)):
                if time.process_time() >= deadline:
                    report["byte_audit_stop"] = "CPU budget reached"
                    byte_counts.clear()
                    break
                ids = tokenize(CHAT.format(PROMPT.format(**by_id[key])))
                if len(ids) != chat[key]:
                    report["byte_audit_stop"] = "chat envelope length mismatch"
                    byte_counts.clear()
                    break
                byte_counts[key] = len(json.dumps(ids, separators=(",", ":")).encode())
        audit_alternatives(rows, solutions, chat, byte_counts, report, ensemble)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--historical", type=Path)
    mode.add_argument("--tokenizer", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--proxy", type=Path, help="new file for a unique unverified ID list only")
    parser.add_argument("--ensemble", type=Path, help="new file for all ambiguous ID lists and union")
    parser.add_argument("--byte-audit", action="store_true", help="compare serialized token sizes")
    parser.add_argument("--all-lengths", action="store_true", help="tokenize all 503 labels")
    args = parser.parse_args()
    outputs = [p.resolve() for p in (args.destination, args.proxy, args.ensemble) if p]
    if not args.tokenizer and (outputs or args.all_lengths or args.byte_audit):
        parser.error("reconstruction options require --tokenizer")
    if len(set(outputs)) != len(outputs):
        parser.error("proxy, ensemble and exact destinations must all differ")
    rows = read_pinned(args.source, PUBLIC, 503)
    report = inspect_public(rows)
    if args.historical:
        report.update(verify_original(rows, read_pinned(args.historical, HISTORICAL, 127)))
    if args.tokenizer:
        from tokenizers import Tokenizer

        path = args.tokenizer
        if path.is_dir():
            path = path / "tokenizer.json"
        tokenizer_bytes = path.read_bytes()
        report.update(tokenizer_sha256=sha(tokenizer_bytes), prompt_sha256=sha(PROMPT.encode()))
        tokenizer = Tokenizer.from_str(tokenizer_bytes.decode())
        tokenizer.no_truncation()
        tokenizer.no_padding()

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False)

        try:
            measure = (lambda text: encode(text).ids) if args.byte_audit or args.ensemble else None
            recover(rows, lambda text: len(encode(text)), args.destination, report,
                    args.all_lengths, args.proxy, args.ensemble, measure)
        except TimeoutError as error:
            report["stop"] = str(error)
    print(json.dumps(report), flush=True)
    return 2 if report["status"] == "not_recovered" else 0


if __name__ == "__main__":
    raise SystemExit(main())
