"""Pin independent public screening text and inspect exact target-token availability offline."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import unicodedata

import switch_ascend_cohort as cohort
import switch_ascend_eval as grader
import switch_auto_quality as quality
import switch_large_rank as local
import switch_rewrite_dataset as fixed
import switch_rewrite_quality as benchmark
from switch_trial import digest, require
from switch_tuning import bound_sha

# The MMLU pin covers the combined official test and five-shot demonstration manifest.
PINS = {
    "gsm8k_train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "gsm8k": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "longbenchv2": "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2",
    "mmlu": "5ac63aa7dc56b1919fe1f7ca768f9c8cd5c0e98aee6474bc138bc976df2baef0",
    "humaneval": "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
}
COUNTS = {"gsm8k_train": 7473, "gsm8k": 1319, "longbenchv2": 503}
ID_PREFIX = "mst-screen-gsm8k-v1/"


def _key(text):
    """Use normalized text only to reject overlaps, never to construct a prompt."""
    require(type(text) is str and text.strip(), "need a nonempty question")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _questions(paths, name):
    ds = "gsm8k" if name == "gsm8k_train" else name
    rows, pin = quality._read(local._input(paths[name]), ds)
    require(pin == PINS[name] and len(rows) == COUNTS[name], f"different {name} source")
    for row in rows:
        yield row.get("question")


def _reserved(paths):
    held = {_key(q) for ds in ("gsm8k", "longbenchv2") for q in _questions(paths, ds)}
    files, pin = grader._snapshot("mmlu", local._input(paths["mmlu"], folder=True))
    require(pin == PINS["mmlu"], "different MMLU test/dev manifest")
    counts = Counter()
    for split in ("test", "dev"):
        for subject in grader.SUBJECTS:
            name = f"{split}/{subject}_{split}.csv"
            require(name in files, "incomplete MMLU manifest")
            rows = grader._csv(files[name])
            require(split == "test" or len(rows) == 5, "incomplete MMLU demonstrations")
            held.update(_key(row[0]) for row in rows)
            counts[split] += len(rows)
    require(counts["test"] == grader.MMLU_SIZE, "incomplete MMLU test split")
    human = grader.load(
        "humaneval", local._input(paths["humaneval"]), expected_sha256=PINS["humaneval"]
    )
    held.update(_key(row["prompt"]) for row in human)
    for text in fixed.corpus().values():
        held.add(_key(text))
        for turn in re.findall(r"<\|im_start\|>user(.*?)<\|im_end\|>", text, flags=re.DOTALL):
            if turn.strip():
                held.add(_key(turn))
    return held


def load(paths):
    """Return original-order, label-free inputs and a text-free provenance summary."""
    require(type(paths) is dict and paths.keys() == PINS.keys(), "need all pinned public sources")
    held = _reserved(paths)
    # build_case also extracts a gold answer. Only use its pinned question template here.
    template = benchmark._scorer()["GSM8K_PROMPT"]
    rows, seen = [], set()
    rejected = dict(held_out=0, duplicate=0)
    version = digest([PINS, fixed.SHA256, benchmark.HYPIC])
    for i, question in enumerate(_questions(paths, "gsm8k_train"), 1):
        stem = _key(question)
        prompt = template.format(question=question)
        keys = {stem, _key(prompt)}
        if not held.isdisjoint(keys):
            rejected["held_out"] += 1
        elif not seen.isdisjoint(keys):
            rejected["duplicate"] += 1
        else:
            seen.update(keys)
            rows.append(dict(id=ID_PREFIX + digest([version, i]), prompt=prompt))
    require(rows, "no independent screening source remains")
    return rows, dict(
        schema="switch-ascend-screen-source/v1",
        purpose="screening_only",
        pins=dict(PINS, query_rewrite=fixed.SHA256),
        formatter_sha256=benchmark.HYPIC,
        rejected=rejected,
        retained=len(rows),
    )


def inspect(target, paths, *, case, metadata=None, discover=False):
    """Expose counts, ceilings and the same joint assignment as build without emitting text."""
    demand, outputs, _ = cohort._demand(case, discover)
    rows, report = load(paths)
    pool, context, info = cohort.source.index(target, rows, case, metadata)
    limit = case.get("baseline", {}).get("max_model_len", context)
    require(type(limit) is int and limit > 0, "invalid baseline context limit")
    ceilings = {n: min(context, limit) - outputs[n] for n in demand}
    counts = {n: len(bucket) for n, bucket in sorted(pool.items())}
    try:
        match = cohort._assign(demand, counts, ceilings, discover)
    except cohort.CohortShortage:
        match = {}
    return dict(
        schema="switch-ascend-screen-inventory/v1",
        screen_source=report,
        case_sha256=digest(case),
        discover=discover,
        available=[dict(input_tokens=n, slots=c) for n, c in counts.items()],
        requests=[
            dict(
                requested=n,
                slots=demand[n],
                ceiling=ceilings[n],
                exact_count=counts.get(n, 0),
                actual=match.get(n),
                independent_widths={
                    str(width): [k for k, c in counts.items() if k <= ceilings[n] and c >= width]
                    for width in sorted({*fixed.WIDTHS, sum(fixed.WIDTHS), demand[n]})
                },
            )
            for n in sorted(demand)
        ],
        complete=bool(match),
        device_requested=False,
        deployment_permitted=False,
        **info,
    )


def build(target, paths, *, case, metadata=None, discover=False):
    """Build the private cohort or reject the entire assignment on any shortage."""
    rows, report = load(paths)
    result = cohort.build(target, rows, case=case, metadata=metadata, discover=discover)
    result["screen_source"] = report
    return result


def verify(result, *, expected_screen_sha256):
    """Verify a separately reviewed canonical cohort digest, never one read from the cohort."""
    report = result.get("screen_source")
    require(
        bound_sha(expected_screen_sha256)
        and digest(result) == expected_screen_sha256
        and type(report) is dict
        and report.get("schema") == "switch-ascend-screen-source/v1"
        and report.get("purpose") == "screening_only"
        and report.get("pins") == dict(PINS, query_rewrite=fixed.SHA256)
        and report.get("formatter_sha256") == benchmark.HYPIC
        and report.get("retained") == result["source_rows"]
        and all(
            type(row["id"]) is str
            and row["id"].startswith(ID_PREFIX)
            and bound_sha(row["id"][len(ID_PREFIX) :])
            for group in result["slots"]
            for row in group
        ),
        "need the independently reviewed screening cohort and matching source pins",
    )


def _output(path):
    from switch_ascend_lease import _private

    out = local._local(path)
    for ancestor in reversed(out.parents):
        require(local._ordinary(ancestor), "need a plain local output directory")
    require(
        not out.resolve().is_relative_to(fixed.ROOT),
        "write the private cohort outside the repository",
    )
    _private(out.parent)
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in (*PINS, "case", "target"):
        cli.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    cli.add_argument("--metadata", type=Path)
    cli.add_argument("--discover", action="store_true")
    cli.add_argument("--out", type=Path, help="write a new private cohort instead of inspecting")
    args = cli.parse_args(argv)

    def read(path):
        return json.loads(local._input(path).read_bytes(), object_pairs_hook=fixed._unique)

    paths = {key: getattr(args, key) for key in PINS}
    case = read(args.case)
    if args.out:
        from switch_ascend_references import check_case

        out = _output(args.out)
        check_case(args.target, case)
    action = build if args.out else inspect
    result = action(
        args.target,
        paths,
        case=case,
        metadata=read(args.metadata) if args.metadata else None,
        discover=args.discover,
    )
    if args.out:
        data = json.dumps(result, sort_keys=True, allow_nan=False).encode()
        with os.fdopen(os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
            stream.write(data)
        pin = digest(result)
        result = {
            k: result[k]
            for k in (
                "case_sha256",
                "selected_lengths",
                "screen_source",
                "source_sha256",
                "device_requested",
            )
        }
        result["screen_cohort_sha256"] = pin
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if args.out or result["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
