"""Regrade the archived 0.2.0 MMLU pairs from the 57 pinned test tables.

Neither predictions, answers, prompts, per-response digests nor labels leave
the host. Never use a diagnostic parser to replace a frozen score.
"""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple
from unittest.mock import patch

from bounds347 import bounds
import mmlu159
import pair186
import sensitivity339
import smoke57
from q64_audit import check, digest, read
from roll187 import STAGES, packet_hash

INDEX = "1eded5cf68c7e46fef2e2262cb27150130c075b9a2ab0bc4d07ae321e90fa0ab"
POST = "f13cdd77ae6a510a3d47cd70f2534a1fd7abb69befff3982897988f8891313a4"
LABELS = frozenset("ABCD")
# Restricted alternate syntax. No search of rationale, no inferred letters,
# no fallback from a truncated response and no access to the gold key.
_PREFIX = r"(?:(?:[Ff]inal )?[Aa]nswer|Final Answer|Correct [Aa]nswer)"
_CORE = r"(?:[A-D]|\([A-D]\)|\\boxed\{(?:[A-D]|\\text\{[A-D]\})\})"
_MATH = rf"(?:{_CORE}|\${_CORE}\$|\\\({_CORE}\\\))"
_VALUE = rf"(?:{_MATH}|\*\*{_MATH}\*\*)"
_FORMATTED = re.compile(
    rf"(?:{_PREFIX}:|\*\*{_PREFIX}:\*\*|\*\*{_PREFIX}\*\*:)?[ \t]*({_VALUE})\.?"
)
_WHOLE = re.compile(rf"\*\*{_PREFIX}:[ \t]*({_MATH})\.?\*\*\.?")


def closing(text, finish):
    if finish != "stop":
        return None
    line = next((s.strip() for s in reversed(text.splitlines()) if s.strip()), "")
    match = _FORMATTED.fullmatch(line) or _WHOLE.fullmatch(line)
    if not match:
        return None
    letter, = re.findall("[A-D]", match[1])
    return letter


def literal(text, finish, options):
    """Also allow a full final line with a label AND its exact option text.

    The label must select the very same option. Do not normalize the answer
    content, use fuzzy matches or search earlier lines. Never accept a bare
    article followed by a sentence.
    """
    label = closing(text, finish)
    if label is not None or finish != "stop":
        return label
    line = next((s.strip() for s in reversed(text.splitlines()) if s.strip()), "")
    if line.startswith("**") and line.endswith("**"):
        line = line[2:-2].strip()
    line = re.sub(rf"^(?:{_PREFIX}:|\*\*{_PREFIX}:\*\*|\*\*{_PREFIX}\*\*:)[ \t]*", "", line)
    for letter, option in zip("ABCD", options, strict=True):
        body = option.strip()
        if not body:
            continue
        for marker in (letter+".", letter+")", letter+":", "("+letter+")"):
            if line in (marker+" "+body, "**"+marker+"** "+body):
                return letter
    return None


def catalog(d):
    # Load only the six pinned offline readers and the immutable test sources.
    smoke57.waves(d)
    import full_quality_owner as o
    import readback_full_quality as rb
    for module in (o, rb):
        check(Path(module.__file__).parent ==
              d.parent.parent / "qwen38-v030-quality-full-ready.ERGCUUjW", "reader")
    f, w, cat, _ = o.frozen()
    post = w.planner.S.S
    check(f["ordered_request_index_sha256"] == INDEX and
          o.ref(post.__file__) == f["sources"]["postprocess"] and
          digest(post.__file__) == POST and digest(mmlu159.__file__) == pair186.RULE,
          "protocol")
    keys = {}
    refs = f["official"]["MMLU"]["dataset_file_refs"]["test"]
    check(len(refs) == 57, "subject count")
    for subject, ref in refs.items():
        with rb.check(ref).open(encoding="utf-8", newline="") as handle:
            for index, fields in enumerate(csv.reader(handle)):
                check(len(fields) == 6 and fields[-1] in LABELS, "official row")
                keys[subject, index] = (fields[-1], tuple(fields[1:5]))
    result = {}
    for _, rows in o.phase_rows(w, cat, f["shards"][13:], "full"):
        for row in rows:
            subject, idx = row["id"].removeprefix("mmlu-").rsplit("-", 1)
            n = len(result)
            check(row["task"] == "MMLU" and row["id"].startswith("mmlu-") and
                  row["task_ordinal"] == n and row["ordinal"] == 1483 + n, "order")
            label, options = keys.pop((subject, int(idx)))
            result[1483+n] = (row["prompt_token_ids_sha256"], label, options)
    check(not keys and len(result) == 14042, "key coverage")
    return result, post


def classify(prediction, gold):
    check(prediction in LABELS or prediction is None, "prediction")
    return "unknown" if prediction is None else "correct" if prediction == gold else "wrong"


class Observation(NamedTuple):
    grades: tuple
    identity: tuple
    conservative: str


def regrade(record, expected, prompt, choice, post):
    key, gold, options = expected
    text, finish = choice["text"], choice["finish_reason"]
    check(key == packet_hash(prompt) and prompt == choice["prompt_token_ids"] and
          record["text"] == sha256(text.encode()).hexdigest() and
          record["finish"] == finish and finish in ("length", "stop"), "wire")
    grade = post.mmlu_grade(text, gold)
    first = grade["prediction"]
    final = mmlu159.strict_line(text) if finish == "stop" else None
    check(gold in LABELS and grade["gold"] == gold and grade["correct"] is (first == gold)
          and first == record["first"] and (first is None) is record["missing"]
          and record["correct"] is (first == gold) and final == record["final"]
          and record["last"] is (None if final is None else final == gold), "regrade")
    alt = closing(text, finish)
    check(final is None or alt == final, "terminal subset")
    exact = literal(text, finish, options)
    consistent = exact is not None and (first is None or exact == first)
    grades = tuple(classify(letter, gold) for letter in (first, final, alt, exact))
    return Observation(grades, (record["text"], finish),
                       ("T" if exact == gold else "F") if consistent else "U")


def verified(root, records, keys, post):
    results = {}
    for path in sorted(root.glob("batch-*")):
        req, resp = path/"REQUEST.json", path/"RESPONSE.json"
        wire = read(path/"HTTP.json")
        check(wire["request"] == digest(req) and wire["response"] == digest(resp), "HTTP bytes")
        for prompt, choice in zip(read(req)["prompt"], read(resp)["choices"], strict=True):
            record = records[len(results)]
            j = record["ordinal"]
            check(j not in results and record["request"] == wire["request"], "binding")
            results[j] = regrade(record, keys[j], prompt, choice, post)
    check(len(results) == len(records), "missing response")
    return results


def profile(groups, keys, old):
    pairs = {}
    for i in STAGES:
        left, right = groups[i]
        check(left.keys() == right.keys() and not pairs.keys() & left.keys(), "pair")
        pairs.update((j, (left[j], right[j])) for j in left)
    check(keys.keys() == pairs.keys(), "all questions")
    cells = Counter()
    changes = defaultdict(list)
    stops = [Counter(), Counter()]
    for j, (a, b) in sorted(pairs.items()):
        equal = a.identity == b.identity
        check(not equal or a == b, "identical responses")
        cells[("=" if equal else "!")+a.conservative+b.conservative] += 1
        for side, row in enumerate((a, b)):
            stops[side][row.identity[1]] += 1
        def category(row):
            return "length" if row.identity[1] == "length" else row.grades[-1]
        x, y = category(a), category(b)
        if (x == "correct") != (y == "correct"):
            changes[x + "_to_" + y].append(j)
    modes = {}
    for m, name in enumerate(("frozen", "terminal", "formatted", "literal")):
        matrix = Counter((a.grades[m], b.grades[m]) for a, b in pairs.values())
        correct = [sum(v for ab, v in matrix.items() if ab[t] == "correct") for t in (0, 1)]
        missing = [sum(v for ab, v in matrix.items() if ab[t] == "unknown") for t in (0, 1)]
        a, b = correct
        check(a > 0, "positive denominator")
        modes[name] = dict(correct=correct, unknown=missing, relative_loss_pct=100*(a-b)/a,
                           transitions={x+"_"+y: v for (x, y), v in sorted(matrix.items())})
    check(modes["terminal"]["correct"] == old["last_correct"] and
          [len(keys)-v for v in modes["terminal"]["unknown"]] == old["last_parsed"], "totals")
    regressions = {str(j): [a.grades[1:], b.grades[1:]] for j, (a, b) in sorted(pairs.items())
                   if a.grades[0] == "correct" and b.grades[0] != "correct"}
    return dict(pairs=len(pairs), scores=modes, frozen_losses_by_terminal_formatted_literal=regressions,
                literal_transitions=changes, stops=stops, conflict_withheld=bounds(cells))


def duplicates(keys):
    grouped = defaultdict(list)
    for j, (k, label, _) in keys.items():
        grouped[k].append((j, label))
    conflicts = sum(len({v for _, v in rows}) > 1 for rows in grouped.values())
    duplicates = {j for rows in grouped.values() if len(rows) > 1 for j, _ in rows}
    return dict(unique_inputs=len(grouped), repeated_rows=len(duplicates),
                conflicting_gold_groups=conflicts), duplicates


def audit(d, job):
    keys, post = catalog(d)
    dup, repeated = duplicates(keys)
    original = pair186._extract
    waiting, groups = {}, {32: {}, 64: {}}

    def record(j, part, k, i, arm, score, stage):
        rows = original(j, part, k, i, arm, score, stage)
        key = k, i
        if arm == "A":
            check(key not in waiting and i not in groups[k], "duplicate A")
            waiting[key] = (j.parent/score["owner"]/"native", rows)
        else:
            check(arm == "B" and key in waiting, "pair order")
            root, native = waiting.pop(key)
            if stage != 170:  # Skip legacy B, re-read A with the supplement instead.
                check(score["wheel"] == pair186.WHEEL and i not in groups[k], "wheel")
                groups[k][i] = (verified(root, native, keys, post),
                                verified(j.parent/score["owner"]/"candidate", rows, keys, post))
        return rows

    with patch.object(pair186, "_extract", record):
        review = sensitivity339.audit(job)
    check(not waiting and all(set(g) == set(STAGES) for g in groups.values()), "76 pairs")
    profiles = {}
    for k, g in groups.items():
        out = profile(g, keys, review["profiles"][str(k)])
        out["frozen_losses_on_repeated_inputs"] = len(
            repeated & set(map(int, out["frozen_losses_by_terminal_formatted_literal"])))
        profiles[str(k)] = out
    return dict(profiles=profiles, wheel=pair186.WHEEL, duplicates=dup,
                review=review["original_review"], responses=4*len(keys),
                subjects=57, original_scoring_changed=False, diagnostic_only=True)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True, allow_nan=False))
