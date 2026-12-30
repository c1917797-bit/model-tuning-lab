"""Select exact, disjoint screening cohorts. Never generate output tokens or change fixed data."""

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path

import switch_ascend_cohort_source as source
import switch_large_rank as local
import switch_rewrite_dataset as fixed
import switch_traffic as traffic
from switch_trial import digest, require


class CohortShortage(ValueError):
    """Report counts without exposing text. Never return an incomplete cohort."""

    def __init__(self, demand, available, ceilings):
        self.needed = dict(demand)
        self.available = dict(available)
        self.ceilings = ceilings
        have = {n: available.get(n, 0) for n in demand}
        top = Counter(available).most_common(8)
        super().__init__(
            f"no complete exact-length assignment, requested slots by input length "
            f"{self.needed}, exact counts {have}, largest available groups {top}, context ceilings {ceilings}"
        )


def _demand(case, discover):
    require(type(discover) is bool, "explicit discovery mode required")
    if discover:
        require(
            case.get("traffic") is None
            and not set(case).intersection(
                {
                    "rewrite_reserves_sha256",
                    "rewrite_profile_sha256",
                    "screen_allocation_sha256",
                    "references",
                    "target_references",
                    "arrival_steps",
                    "policy",
                }
            ),
            "discover lengths before binding traffic, references, profiles or prices",
        )
    require("hypic_replay" not in case, "text-only cohorts required")
    mix = traffic.distribution(case)
    demand, outputs, keys = Counter(), Counter(), set()
    for w, spec in zip(case["workloads"], mix):
        require(
            w.keys() == {"input_tokens", "output_tokens", "weight", "batch"}
            and type(w["input_tokens"]) is int
            and 0 < w["input_tokens"] < 2**31
            and type(w["output_tokens"]) is int
            and 2 <= w["output_tokens"] < 2**31
            and type(w["weight"]) in (int, float)
            and 0 < w["weight"] <= 2**31
            and w["batch"] <= 128,
            "invalid joint screening workload",
        )
        length = w["input_tokens"]
        key = length, w["output_tokens"], w["batch"]
        require(key not in keys, "duplicate workload")
        keys.add(key)
        demand[length] += spec["concurrency"]
        outputs[length] = max(outputs[length], w["output_tokens"])
    return demand, outputs, mix


def _assign(demand, available, ceilings, discover):
    # Keep one observed length for every requested length across all concurrency levels.
    # Discovery minimizes total absolute token deviation while preserving strict order.
    wanted = sorted(demand)
    if not discover:
        if all(n <= ceilings[n] and available.get(n, 0) >= demand[n] for n in wanted):
            return {n: n for n in wanted}
        raise CohortShortage(demand, available, ceilings)
    best = [(0, None)] + [None] * len(wanted)
    for actual, count in sorted(available.items()):
        # Descending updates prevent reusing this bucket twice.
        for i in range(len(wanted), 0, -1):
            prev, goal = best[i - 1], wanted[i - 1]
            if prev is None or count < demand[goal] or actual > ceilings[goal]:
                continue
            cost = prev[0] + abs(actual - goal) * demand[goal]
            if best[i] is None or cost < best[i][0]:
                best[i] = cost, (actual, prev[1])
    if best[-1] is None:
        raise CohortShortage(demand, available, ceilings)
    node, result = best[-1][1], {}
    for goal in reversed(wanted):
        result[goal], node = node
    return result


def build(target, rows, *, case, metadata=None, discover=False):
    """Return a new case and aligned prompts/slots. Keep original IDs and exact raw text."""
    plan = deepcopy(case)
    demand, outputs, mix = _demand(plan, discover)
    pool, context, info = source.index(target, rows, plan, metadata)
    limit = plan.get("baseline", {}).get("max_model_len", context)
    require(type(limit) is int and limit > 0, "invalid baseline context limit")
    cap = min(context, limit)
    ceilings = {n: cap - outputs[n] for n in demand}
    available = {n: len(bucket) for n, bucket in pool.items()}
    match = _assign(demand, available, ceilings, discover)
    prompts, slots, pins, offsets = [], [], {}, Counter()
    for w, spec in zip(plan["workloads"], mix):
        n = match[w["input_tokens"]]
        w["input_tokens"] = n
        start = offsets[n]
        offsets[n] += spec["concurrency"]
        block = pool[n][start : offsets[n]]
        prompts.append([text for text, _ in block])
        slots.append([slot for _, slot in block])
        for _, slot in block:
            pins[slot["prompt_sha256"]] = slot["input_ids_sha256"]
    require(len(pins) == traffic.request_count(plan), "overlapping or incomplete screening cohort")
    return dict(
        schema="switch-ascend-cohort/v1",
        case=plan,
        case_sha256=digest(plan),
        prompts=prompts,
        slots=slots,
        input_pins=pins,
        requested_workloads_sha256=digest(case["workloads"]),
        selected_lengths=[
            dict(requested=n, actual=match[n], slots=demand[n]) for n in sorted(demand)
        ],
        device_requested=False,
        deployment_permitted=False,
        **info,
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "rows", "case", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--metadata", type=Path)
    cli.add_argument("--discover", action="store_true")
    args = cli.parse_args(argv)

    def read(path):
        return json.loads(local._input(path).read_bytes(), object_pairs_hook=fixed._unique)

    cohort = build(
        args.target,
        args.rows,
        case=read(args.case),
        metadata=read(args.metadata) if args.metadata else None,
        discover=args.discover,
    )
    out = local._local(args.out)
    for ancestor in reversed(out.parents):
        require(local._ordinary(ancestor), "need a plain local output directory")
    data = json.dumps(cohort, sort_keys=True, allow_nan=False).encode()
    with os.fdopen(os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(data)
    print(
        json.dumps(
            {
                k: cohort[k]
                for k in ("case_sha256", "selected_lengths", "excluded", "device_requested")
            }
        )
    )


if __name__ == "__main__":
    main()
