"""Validate mixed HYPIC construction, reuse and native bypass on fixed text batches."""

from collections import Counter
import math
import re

from switch_trial import digest, require

SCHEMA = "switch-hypic-replay/v2"
PATHS = ("build", "replay", "bypass")


def mixed(case):
    return (case.get("hypic_replay") or {}).get("schema") == SCHEMA


def valid_id(value):
    return type(value) in (str, int) and bool(str(value).strip())


def routes(work, spec):
    rows = spec["routes"]
    require(type(rows) is list and len(rows) == work["batch"], "incomplete HYPIC routes")
    planned = {}
    builders = set()
    for row in rows:
        require(
            type(row) is dict
            and set(row) == {"id", "path", "prefix_sha256"}
            and valid_id(row["id"])
            and row["id"] not in planned
            and row["path"] in PATHS,
            "invalid HYPIC route",
        )
        key = row["prefix_sha256"]
        if row["path"] == "bypass":
            require(key is None, "native bypass has no replay key")
        else:
            require(
                type(key) is str and re.fullmatch("[0-9a-f]{64}", key) and key != "0" * 64,
                "missing HYPIC prefix identity",
            )
        if row["path"] == "build":
            builders.add(key)
        planned[row["id"]] = row
    require(
        all(r["prefix_sha256"] in builders for r in rows if r["path"] == "replay"),
        "HYPIC replay needs a build in the same workload",
    )
    return planned


def features(work, spec, cfg, size, chunked):
    """Lower bounds, assuming balanced replicas. Never a measured saving."""
    counts = Counter(r["path"] for r in spec["routes"])
    width = cfg["max_num_batched_tokens"]
    n, length = work["batch"], work["input_tokens"]
    chunk = cfg["prefill_chunk"] if chunked else length
    hot = counts["replay"]
    full = n - hot
    physical = length * full + size * hot
    ordinary_steps = math.ceil(length / chunk)
    slots = cfg["dp"] * min(cfg["batch"], cfg["max_num_seqs"])
    # The producer must finish before the first consumer. An aggregate
    # throughput bound alone misses that serial dependency.
    floor = max(
        math.ceil(physical / (width * cfg["dp"])),
        math.ceil((full * ordinary_steps + hot) / slots),
        ordinary_steps + int(hot > 0),
    )
    return (
        math.log2(1 + floor) / 4,
        physical / (width * cfg["dp"] * floor),
        counts["build"] * spec["shared_prefix_tokens"] / (width * cfg["dp"]),
    )


def tail_ns(batch):
    """Additional wall time after the last response, concurrent across ranks."""
    tails = batch.get("hypic_tail_ns")
    require(
        type(tails) is dict
        and tails.keys() == batch["rank_proofs"].keys()
        and tails
        and all(type(v) is int and 0 <= v < 2**63 for v in tails.values()),
        "missing or invalid HYPIC drain time",
    )
    return max(tails.values())


def completed_rate(batch):
    """Include non-overlapping cache finalization once, without changing token latency."""
    requests = batch["requests"]
    wall_ms = max(r["end_ms"] for r in requests) + tail_ns(batch) / 1_000_000
    return 1000 * sum(r["tokens"] for r in requests) / wall_ms


def seal(batch, request_pin, work_pin, round_index):
    """Post-stream commitment. The collector supplies the trusted observation."""
    return digest(
        [
            "switch-hypic-observation/v1",
            request_pin,
            work_pin,
            round_index,
            {k: v for k, v in batch.items() if k != "hypic_observation_sha256"},
        ]
    )


def verify_paths(case, batch, cfg, index, replicas):
    work = case["workloads"][index]
    spec = case["hypic_replay"]["workloads"][index]
    planned = routes(work, spec)
    ids = [r["id"] for r in batch["requests"]]
    require(
        len(ids) == len(planned) and all(valid_id(x) for x in ids) and set(ids) == planned.keys(),
        "HYPIC input IDs differ from declared routes",
    )
    length = work["input_tokens"]
    restore = spec["shared_prefix_tokens"] - spec["seam_sink_tokens"]
    chunk = cfg["prefill_chunk"] if case.get("chunked_prefill", True) else length
    actual = {}
    for events in replicas.values():
        finished = {}
        paths = {}
        progress = Counter()
        previous = -1
        used = set()
        load = 0
        for e in events:
            require(
                type(e) is dict
                and set(e)
                == {"id", "step", "path", "source_id", "physical_tokens", "restored_tokens"}
                and valid_id(e["id"])
                and e["id"] in planned
                and type(e["step"]) is int
                and e["step"] >= 0
                and e["step"] >= previous
                and type(e["physical_tokens"]) is int
                and e["physical_tokens"] > 0
                and type(e["restored_tokens"]) is int,
                "malformed HYPIC event",
            )
            i, step, path = e["id"], e["step"], e["path"]
            if step != previous:
                used = set()
                load = 0
                previous = step
            require(
                i not in actual
                and i not in used
                and i not in finished
                and path in (planned[i]["path"], "bypass")
                and paths.setdefault(i, path) == path,
                "duplicate or unexpected HYPIC route",
            )
            used.add(i)
            amount = e["physical_tokens"]
            load += amount
            require(
                len(used) <= min(cfg["batch"], cfg["max_num_seqs"])
                and load <= cfg["max_num_batched_tokens"],
                "mixed HYPIC step over capacity",
            )
            source = e["source_id"]
            if path == "replay":
                require(
                    valid_id(source)
                    and source in finished
                    and finished[source] < step
                    and paths[source] == "build"
                    and planned[source]["prefix_sha256"] == planned[i]["prefix_sha256"]
                    and e["restored_tokens"] == restore
                    and amount == length - restore,
                    "HYPIC replay without matching completed local build",
                )
            else:
                require(
                    source is None
                    and e["restored_tokens"] == 0
                    and amount <= chunk
                    and (case.get("chunked_prefill", True) or amount == length),
                    "invalid HYPIC cold or bypass chunk",
                )
            progress[i] += amount + e["restored_tokens"]
            require(progress[i] <= length, "excess HYPIC input tokens")
            if progress[i] == length:
                finished[i] = step
        require(finished.keys() == paths.keys(), "incomplete HYPIC cold or bypass input")
        actual.update(paths)
    require(actual.keys() == planned.keys(), "missing HYPIC request events")
    observed = Counter(actual.values())
    fallback = sum(actual[i] != planned[i]["path"] for i in actual)
    restored = observed["replay"] * restore
    return dict(
        **{k: observed[k] for k in PATHS},
        fallback=fallback,
        requests=len(ids),
        input_tokens=length * len(ids),
        restored_tokens=restored,
        physical_tokens=length * len(ids) - restored,
    )


def summarize(rows):
    results = {}
    for arm, records in rows.items():
        total = Counter()
        for row in records:
            total.update(row)
        results[arm] = dict(
            total,
            request_hit_rate=total["replay"] / total["requests"],
            token_coverage=total["restored_tokens"] / total["input_tokens"],
        )
    return dict(by_arm=results, matched=all(not r["fallback"] for r in results.values()))


def missed(row):
    return row.get("replay_mix", {}).get("matched") is False
