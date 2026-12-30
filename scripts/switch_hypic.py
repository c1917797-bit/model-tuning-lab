"""Opt-in HYPIC scheduling for an offline comparison of two replay layouts.

Both configurations use the declared implementation. An ordinary native
prefix cache is a different mechanism. No device discovery or runtime calls.
"""

from collections import Counter
import re

import switch_hypic_mix as mix
from switch_trial import digest, require


def physical_tokens(length, shared, seam):
    """The private suffix and the seam must fit in a single scheduler step."""
    require(
        all(type(n) is int for n in (length, shared, seam)) and 0 <= seam < shared < length,
        "invalid HYPIC prefix or seam",
    )
    return length - shared + seam


def demand(case):
    spec = case.get("hypic_replay")
    require(
        type(spec) is dict
        and set(spec) == {"schema", "implementation_sha256", "workloads"}
        and spec["schema"] in ("switch-hypic-replay/v1", mix.SCHEMA)
        and isinstance(spec["implementation_sha256"], str)
        and re.fullmatch("[0-9a-f]{64}", spec["implementation_sha256"])
        and spec["implementation_sha256"] != "0" * 64
        and type(spec["workloads"]) is list
        and len(spec["workloads"]) == len(case["workloads"]) > 0,
        "invalid HYPIC replay contract",
    )
    # This version proves one fixed set of requests per timed sample. Neither
    # native cache hit rates nor mixed-arrival trace IDs attest a replay.
    require(
        case.get("traffic") is None
        and not any(
            k in case for k in ("speculation", "rewrite_profile_sha256", "rewrite_reserves_sha256")
        )
        and "vision_config" not in case["model"],
        "HYPIC replay requires a separate fixed text workload",
    )
    floors = []
    fields = {"workload_sha256", "shared_prefix_tokens", "seam_sink_tokens"}
    if mix.mixed(case):
        fields.add("routes")
    for work, row in zip(case["workloads"], spec["workloads"]):
        require(
            type(row) is dict
            and set(row) == fields
            and row["workload_sha256"] == digest(work)
            and "vision" not in work,
            "misaligned HYPIC replay workload",
        )
        size = physical_tokens(
            work["input_tokens"], row["shared_prefix_tokens"], row["seam_sink_tokens"]
        )
        if mix.mixed(case):
            paths = mix.routes(work, row)
            if not any(r["path"] == "replay" for r in paths.values()):
                size = 0
        floors.append(size)
    return dict(
        replay_floor_tokens=max(floors), replay_tokens=floors, hypic_replay_sha256=digest(spec)
    )


def reduce_domains(axes, domains, floor):
    """Count infeasible combinations without materializing the full product."""
    import math

    removed = {}
    for axis, minimum, reason in (
        ("max_num_batched_tokens", floor, "replay_budget"),
        ("prefix_cache", None, "replay_native_cache"),
        ("mtp", None, "replay_mtp"),
    ):
        i = axes.index(axis)
        old = domains[i]
        keep = [x for x in old if (x >= minimum if minimum is not None else x == 0)]
        if len(keep) < len(old):
            removed[reason] = (len(old) - len(keep)) * math.prod(
                len(d) for j, d in enumerate(domains) if i != j
            )
            domains[i] = keep
    return removed


def rank_pin(batch, rank, work_pin, record):
    """Bind each rank's actual events to one activation, workload and sample."""
    return digest(
        [
            "switch-hypic-hits/v1",
            batch["sample_id"],
            batch["runtime_sha256"],
            batch["activation"],
            work_pin,
            rank,
            batch["rank_proofs"][rank],
            {k: v for k, v in record.items() if k != "trace_sha256"},
        ]
    )


def verify_hits(case, batch, cfg, index, warmup):
    """Require a full execution trace on each timed arm before admitting a label."""
    if "hypic_replay" not in case:
        require("hypic_hits" not in batch, "unexpected HYPIC hits")
        return
    if warmup:
        # The warmup may create state. Never count it as evidence of a hot read.
        require("hypic_hits" not in batch, "HYPIC warmup cannot supply timed hits")
        return
    spec = case["hypic_replay"]["workloads"][index]
    work = case["workloads"][index]
    size = physical_tokens(
        work["input_tokens"], spec["shared_prefix_tokens"], spec["seam_sink_tokens"]
    )
    hits = batch.get("hypic_hits")
    require(
        type(hits) is dict and hits.keys() == batch["rank_proofs"].keys(),
        "missing HYPIC rank observations",
    )
    replicas = {}
    counts = Counter()
    for rank, record in hits.items():
        require(
            type(record) is dict
            and set(record) == {"replica", "events", "trace_sha256"}
            and type(record["replica"]) is int
            and 0 <= record["replica"] < cfg["dp"]
            and type(record["events"]) is list
            and rank_pin(batch, rank, spec["workload_sha256"], record) == record["trace_sha256"],
            "unbound HYPIC rank trace",
        )
        replica = record["replica"]
        counts[replica] += 1
        events = record["events"]
        require(
            digest(replicas.setdefault(replica, events)) == digest(events),
            "HYPIC rank disagreement within replica",
        )
    require(
        len(counts) == cfg["dp"] and set(counts.values()) == {cfg["tp"] * cfg["pp"]},
        "incomplete HYPIC replica",
    )
    if mix.mixed(case):
        return mix.verify_paths(case, batch, cfg, index, replicas)

    def valid_id(value):
        return type(value) in (str, int) and bool(str(value).strip())

    requested = [r["id"] for r in batch["requests"]]
    require(
        len(requested) == work["batch"] and all(valid_id(i) for i in requested),
        "invalid HYPIC request IDs",
    )
    seen = set()
    for events in replicas.values():
        loads = Counter()
        for event in events:
            require(
                type(event) is dict
                and set(event) == {"id", "step", "restored_tokens", "physical_tokens"}
                and valid_id(event["id"])
                and all(
                    type(event[k]) is int for k in ("step", "physical_tokens", "restored_tokens")
                )
                and event["id"] not in seen
                and event["step"] >= 0
                and event["physical_tokens"] == size
                and event["restored_tokens"] == work["input_tokens"] - size,
                "HYPIC replay missing or inconsistent",
            )
            seen.add(event["id"])
            loads[event["step"]] += size
            require(
                loads[event["step"]] // size <= min(cfg["max_num_seqs"], cfg["batch"]),
                "HYPIC replay step exceeds replica sequence budget",
            )
            require(
                loads[event["step"]] <= cfg["max_num_batched_tokens"],
                "HYPIC replay step exceeds token budget",
            )
    require(len(seen) == len(requested) and seen == set(requested), "incomplete HYPIC request hits")
