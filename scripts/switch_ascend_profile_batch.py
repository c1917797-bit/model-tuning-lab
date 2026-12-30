"""One immutable diagnostic batch from the reviewed screening cohort, before any charge."""

from collections import Counter
from fractions import Fraction
from itertools import product

import switch_profile_chunks as chunks
from switch_rewrite_dataset import WIDTHS
from switch_traffic import distribution
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

PIN = "profile_batch_sha256"
PROMPTS = "profile_prompts_sha256"
DECODE = chunks.OUTPUT_LIMIT
_PLACEMENTS = 131072


def manifest(plan):
    """Same ordered request identities that the workers must observe on the native arm."""
    return [dict(tokens=s["input_tokens"], sha256=s["input_ids_sha256"]) for s in plan["selected"]]


def _limits(configs, multi):
    # Keep module loading independent of the host and use its pure scheduler
    # checks before considering a narrower subset of the approved requests.
    from switch_ascend_engine import sync_issues

    lanes = {}
    longest = None
    for cfg in configs:
        dp = cfg["dp"]
        chunk = cfg["chunked_prefill"]
        require(
            type(chunk) is bool
            and all(
                type(cfg[k]) is int and cfg[k] > 0
                for k in (
                    "dp",
                    "max_num_seqs",
                    "max_num_batched_tokens",
                    "prefill_chunk",
                    "max_model_len",
                )
            ),
            "invalid profile scheduler limits",
        )
        tokens = cfg["max_num_batched_tokens"]
        # External DP splits the job into independent DP1 frontends. A disabled
        # threshold remains a search setting but the launcher passes zero.
        issues = sync_issues(
            dict(
                data_parallel_size=1,
                enable_chunked_prefill=chunk,
                long_prefill_token_threshold=cfg["prefill_chunk"] if chunk else 0,
                max_num_seqs=cfg["max_num_seqs"],
                max_num_batched_tokens=tokens,
                max_model_len=cfg["max_model_len"],
            )
        )
        require(not issues, "incompatible profile scheduler: " + ", ".join(issues))
        if multi:
            require(
                type(cfg.get("tp")) is int
                and cfg["tp"] > 0
                and all(
                    type(cfg.get(k)) is int and cfg[k] == v
                    for k, v in (("pp", 1), ("mtp", 0), ("prefix_cache", 0))
                ),
                "target diagnostics require cold PP1 without speculation",
            )
        # If a whole chunk exceeds the step budget, only shorter inputs fit.
        limit = tokens
        if chunk and cfg["prefill_chunk"] <= tokens:
            limit = cfg["prefill_chunk"] * (chunks.MAX_PASSES if multi else 1)
        limit = min(limit, cfg["max_model_len"] - DECODE)
        longest = limit if longest is None else min(longest, limit)
        count = cfg["max_num_seqs"]
        left, right = lanes.get(dp, (count, tokens))
        lanes[dp] = min(count, left), min(tokens, right)
    require(lanes, "missing diagnostic configurations")
    return dict(sorted(lanes.items())), longest


def _budgets(lengths, configs):
    """Keep distinct chunk policies even when they share the same replica count."""
    budgets = {}
    for cfg in configs:
        width = cfg["prefill_chunk"] if cfg["chunked_prefill"] else max(lengths)
        key = cfg["dp"], tuple(min(n, width) for n in lengths)
        cap = cfg["max_num_batched_tokens"]
        budgets[key] = min(cap, budgets.get(key, cap))
    return budgets


def _fits(counts, budgets):
    """Reject impossible shapes before enumerating orders with equivalent lane loads."""
    for (dp, costs), cap in budgets.items():
        if sum(n * cost for n, cost in zip(counts, costs)) > dp * cap:
            return False
        # A partial chunk's unused capacity cannot migrate to a different replica.
        for size in set(costs):
            large = sum(n for n, cost in zip(counts, costs) if cost >= size)
            if large > dp * (cap // size):
                return False
    return True


def _order(lengths, counts, lanes, budgets=None, fuel=None):
    """Longest-first placement with exact backtracking across all i % dp partitions.

    Two empty positions can be merged only if they belong to the same lane for
    every approved layout. Backtracking is bounded by the largest screened width.
    """
    work = sorted(
        (i for i, count in enumerate(counts) for _ in range(count)),
        key=lambda i: -lengths[i],
    )
    paths = [tuple(j % dp for dp in lanes) for j in range(len(work))]
    free = Counter(paths)
    sums = [[0] * dp for dp in lanes]
    squares = [[0] * dp for dp in lanes]
    if budgets is None:
        budgets = {(dp, tuple(lengths)): cap for dp, (_, cap) in lanes.items()}
    # Keep balancing by actual prompt lengths. Only admission uses the first
    # allocation, since later chunks and single-token decode cannot exceed it.
    limits = [(tuple(lanes).index(dp), costs, [cap] * dp) for (dp, costs), cap in budgets.items()]
    assigned = {p: [] for p in free}

    def place(index):
        if index == len(work):
            return True
        if fuel is not None:
            require(next(fuel, None) is not None, "profile placement budget exhausted")
        i = work[index]
        n = lengths[i]
        options = []
        for p, slots in free.items():
            if not slots or any(costs[i] > left[p[k]] for k, costs, left in limits):
                continue
            # Minimize incremental pairwise imbalance for both attention work and context.
            options.append(
                (
                    sum(squares[k][r] for k, r in enumerate(p)),
                    sum(sums[k][r] for k, r in enumerate(p)),
                    p,
                )
            )
        for _, _, p in sorted(options):
            free[p] -= 1
            assigned[p].append(i)
            for k, costs, left in limits:
                left[p[k]] -= costs[i]
            for k, r in enumerate(p):
                sums[k][r] += n
                squares[k][r] += n * n
            if place(index + 1):
                return True
            for k, costs, left in limits:
                left[p[k]] += costs[i]
            for k, r in enumerate(p):
                sums[k][r] -= n
                squares[k][r] -= n * n
            assigned[p].pop()
            free[p] += 1
        return False

    if place(0):
        return [assigned[p].pop(0) for p in paths]
    return None


def _select(workloads, widths, weights, configs, multi):
    lanes, longest = _limits(configs, multi)
    require(longest >= 2, "no common diagnostic context with 129 decode tokens")
    lengths = [w["input_tokens"] for w in workloads]
    total = sum(weights)
    lower = max(lanes)
    upper = min(max(WIDTHS), min(dp * seq for dp, (seq, _) in lanes.items()))
    budgets = _budgets(lengths, configs)
    # Calibration supplies four independent groups. A simultaneous diagnostic
    # never exceeds the largest approved group or manufactures extra requests.
    bounds = [
        range(1 + min(n, upper)) if 2 <= width <= longest else range(1)
        for n, width in zip(widths, lengths)
    ]
    candidates = []
    for counts in product(*bounds):
        batch = sum(counts)
        if not lower <= batch <= upper or not _fits(counts, budgets):
            continue
        present = [i for i, n in enumerate(counts) if n]
        mass = sum(weights[i] for i in present)
        tv = sum(abs(n * total - weight * batch) for n, weight in zip(counts, weights)) / (
            2 * batch * total
        )
        candidates.append((-len(set(lengths[i] for i in present)), -mass, tv, -batch, counts))
    tried = set()
    # Share a deterministic work bound across shapes. Never substitute a
    # lower-ranked shape when a better one remains unverified at exhaustion.
    fuel = iter(range(_PLACEMENTS)) if multi else None
    for _, _, tv, _, counts in sorted(candidates):
        shape = tuple(sorted(n for n, count in zip(lengths, counts) for _ in range(count)))
        if shape in tried:
            continue
        tried.add(shape)
        order = _order(lengths, counts, lanes, budgets, fuel)
        if order is not None:
            return counts, order, float(tv), lanes, longest
    raise ValueError("no common profile batch across approved layouts")


def _cohort(case, slots):
    loads = case["workloads"]
    mix = distribution(case)
    widths = [r["concurrency"] for r in mix]
    require(
        len(loads) == len(slots) == len(WIDTHS)
        and all(len(g) == n for g, n in zip(slots, widths))
        and all(type(w["input_tokens"]) is int and w["input_tokens"] > 0 for w in loads),
        "incomplete profile screening cohort",
    )
    pins, tokens = set(), set()
    for w, group in zip(loads, slots):
        for slot in group:
            prompt, seq = slot["prompt_sha256"], slot["input_ids_sha256"]
            require(
                slot["input_tokens"] == w["input_tokens"]
                and bound_sha(prompt)
                and bound_sha(seq)
                and prompt not in pins
                and seq not in tokens,
                "changed length or duplicate diagnostic input",
            )
            pins.add(prompt)
            tokens.add(seq)
    multi = case.get("target_replicas", False)
    require(type(multi) is bool, "ambiguous target replica switch")
    weights = [Fraction(str(w["weight"])) for w in loads]
    require(all(v > 0 for v in weights), "nonpositive profile workload weight")
    return loads, mix, widths, weights, multi


def _possible(lengths, widths, configs, multi, fuel):
    """Exact existence check. Leave the traffic objective to the final joint plan."""
    lanes, longest = _limits(configs, multi)
    width = max(lanes)
    if width > max(WIDTHS) or any(width > dp * seq for dp, (seq, _) in lanes.items()):
        return False
    # Any feasible order can lose its suffix after max(dp) without changing
    # a remaining slot's replica. Replacing the survivors, in length order,
    # with the shortest eligible prompts cannot raise any first-step cost.
    counts = [0] * len(lengths)
    left = width
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        if 2 <= lengths[i] <= longest:
            counts[i] = min(widths[i], left)
            left -= counts[i]
    if left:
        return False
    budgets = _budgets(lengths, configs)
    return _fits(counts, budgets) and _order(lengths, counts, lanes, budgets, fuel) is not None


def shortlist(case, native, candidates, limit):
    """Preserve screen order and reserve places only for jointly diagnosable treatments."""
    from switch_ascend_control_pick import options

    require(type(limit) is int and 1 <= limit <= 129, "invalid candidate budget")
    chunk = case.get("chunked_prefill", True)
    require(
        native["name"] == "new_native"
        and native["case_sha256"] == digest(case)
        and digest(native["config"]) == digest(case["baseline"])
        and native["chunked_prefill"] is chunk
        and native["arm"]["tokenizer_sha256"]
        == case["checkpoints"]["target"]["tokenizer_bundle_sha256"],
        "different native diagnostic contract",
    )
    loads, _, widths, _, multi = _cohort(case, native["slots"])
    lengths = [w["input_tokens"] for w in loads]
    configs = [dict(native["config"], chunked_prefill=chunk)]
    kept, deferred = [], []
    fuel = iter(range(_PLACEMENTS))
    for row in candidates:
        cfg = row["config"]
        require(
            row["engine_sha256"] == digest(options(case, cfg))
            and cfg["tp"] * cfg["pp"] * cfg["dp"] == native["arm"]["devices"]
            and (multi or cfg["dp"] == 1)
            and not cfg["prefix_cache"],
            "different diagnostic candidate engine or topology",
        )
        current = dict(cfg, chunked_prefill=chunk)
        if not _possible(lengths, widths, [*configs, current], multi, fuel):
            deferred.append(dict(config_sha256=digest(cfg), reasons=["no_common_profile_batch"]))
            continue
        kept.append(row)
        configs.append(current)
        if len(kept) == limit:
            break
    return kept, deferred


def plan(case, slots, configs):
    """Build a text-free selection from calibration slots or re-encoded native references."""
    loads, mix, widths, weights, multi = _cohort(case, slots)
    counts, order, distance, lanes, longest = _select(loads, widths, weights, configs, multi)
    indexes = Counter()
    selected = []
    for group in order:
        # Evenly spaced ranks in the original arrival order. Never pick by answer or timing.
        index = (2 * indexes[group] + 1) * widths[group] // (2 * counts[group])
        indexes[group] += 1
        row = slots[group][index]
        selected.append(
            dict(
                group=group,
                slot=index,
                input_ids_sha256=row["input_ids_sha256"],
                input_tokens=row["input_tokens"],
            )
        )
    sizes = [item["input_tokens"] for item in selected]
    schedules = {}
    if multi:
        for cfg in configs:
            if cfg["chunked_prefill"] and max(sizes) > cfg["prefill_chunk"]:
                schedules[digest(cfg)] = chunks.build(sizes, cfg)
    return dict(
        schema="switch-ascend-profile-batch/v1",
        planner_sha256=script_id("switch_ascend_profile_batch.py"),
        tokenizer_sha256=case["checkpoints"]["target"]["tokenizer_bundle_sha256"],
        cohort_sha256=digest(slots),
        settings_sha256=sorted(set(map(digest, configs))),
        **(
            dict(
                chunk_plans=dict(sorted(schedules.items())), chunk_planner_sha256=chunks.code_pin()
            )
            if schedules
            else {}
        ),
        traffic_sha256=digest([loads, mix]),
        selected=selected,
        width=len(selected),
        decode_reserve=DECODE,
        counts=list(counts),
        missing_groups=[i for i, n in enumerate(counts) if not n],
        max_prompt_tokens=longest,
        total_variation=distance,
        layouts=[
            dict(
                dp=dp,
                tokens=[sum(sizes[i::dp]) for i in range(dp)],
                counts=[len(sizes[i::dp]) for i in range(dp)],
                max_num_seqs=seq,
                max_num_batched_tokens=cap,
            )
            for dp, (seq, cap) in lanes.items()
        ],
        # Simultaneous uncached execution does not reproduce arrival gaps or cache hits.
        diagnostic_only=True,
        arrival_replayed=False,
        cache_hits_replayed=False,
        device_requested=False,
        deployment_permitted=False,
    )


def from_contracts(case, contracts):
    arms = [c for c in contracts if c["name"] in ("new_native", "new_optimized")]
    require(
        len(arms) >= 2
        and sum(c["name"] == "new_native" for c in arms) == 1
        and all(c["slots"] == arms[0]["slots"] for c in arms),
        "unpaired diagnostic cohort",
    )
    configs = [dict(c["config"], chunked_prefill=c["chunked_prefill"]) for c in arms]
    return plan(case, arms[0]["slots"], configs)


def resolve(case, references, groups, configs, provided=None):
    """Rebuild the approved selection from actual IDs. No IDs are stored in the plan."""
    require(
        len(groups) == len(references)
        and all(len(g) == len(refs) for g, refs in zip(groups, references)),
        "incomplete encoded profile groups",
    )
    slots = [
        [
            dict(
                id=ref["id"],
                prompt_sha256=ref["prompt_sha256"],
                input_ids_sha256=digest(seq),
                input_tokens=len(seq),
            )
            for ref, seq in zip(refs, g)
        ]
        for g, refs in zip(groups, references)
    ]
    report = plan(case, slots, configs)
    require(
        (PIN not in case and PROMPTS not in case)
        or (digest(report) == case.get(PIN) and digest(manifest(report)) == case.get(PROMPTS)),
        "profile batch differs from approved calibration",
    )
    ids = [groups[item["group"]][item["slot"]] for item in report["selected"]]
    require(
        provided is None or digest(provided) == digest(ids),
        "manual profile differs from selected screening requests",
    )
    return report, ids
