"""One immutable diagnostic batch from the reviewed screening cohort, before any charge."""

from collections import Counter
from fractions import Fraction
from itertools import product

from switch_rewrite_dataset import WIDTHS
from switch_traffic import distribution
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

PIN = "profile_batch_sha256"
PROMPTS = "profile_prompts_sha256"
DECODE = 129


def manifest(plan):
    """Same ordered request identities that the workers must observe on the native arm."""
    return [dict(tokens=s["input_tokens"], sha256=s["input_ids_sha256"]) for s in plan["selected"]]


def _limits(configs):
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
        limit = min(
            tokens, cfg["max_model_len"] - DECODE, cfg["prefill_chunk"] if chunk else tokens
        )
        longest = limit if longest is None else min(longest, limit)
        count = cfg["max_num_seqs"]
        left, right = lanes.get(dp, (count, tokens))
        lanes[dp] = min(count, left), min(tokens, right)
    require(lanes and longest >= 2, "no common diagnostic context with 129 decode tokens")
    return dict(sorted(lanes.items())), longest


def _order(lengths, counts, lanes):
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
    caps = [limit for _, limit in lanes.values()]
    assigned = {p: [] for p in free}

    def place(index):
        if index == len(work):
            return True
        i = work[index]
        n = lengths[i]
        options = []
        for p, slots in free.items():
            if not slots or any(sums[k][r] + n > caps[k] for k, r in enumerate(p)):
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
            for k, r in enumerate(p):
                sums[k][r] += n
                squares[k][r] += n * n
            if place(index + 1):
                return True
            for k, r in enumerate(p):
                sums[k][r] -= n
                squares[k][r] -= n * n
            assigned[p].pop()
            free[p] += 1
        return False

    if place(0):
        return [assigned[p].pop(0) for p in paths]
    return None


def _select(workloads, widths, configs):
    lanes, longest = _limits(configs)
    lengths = [w["input_tokens"] for w in workloads]
    weights = [Fraction(str(w["weight"])) for w in workloads]
    require(all(v > 0 for v in weights), "nonpositive profile workload weight")
    total = sum(weights)
    lower = max(lanes)
    upper = min(max(WIDTHS), min(dp * seq for dp, (seq, _) in lanes.items()))
    budget = min(dp * cap for dp, (_, cap) in lanes.items())
    # Calibration supplies four independent groups. A simultaneous diagnostic
    # never exceeds the largest approved group or manufactures extra requests.
    bounds = [
        range(1 + min(n, upper)) if 2 <= width <= longest else range(1)
        for n, width in zip(widths, lengths)
    ]
    candidates = []
    for counts in product(*bounds):
        batch = sum(counts)
        if not lower <= batch <= upper or sum(n * w for n, w in zip(counts, lengths)) > budget:
            continue
        present = [i for i, n in enumerate(counts) if n]
        mass = sum(weights[i] for i in present)
        tv = sum(abs(n * total - weight * batch) for n, weight in zip(counts, weights)) / (
            2 * batch * total
        )
        candidates.append((-len(set(lengths[i] for i in present)), -mass, tv, -batch, counts))
    tried = set()
    for _, _, tv, _, counts in sorted(candidates):
        shape = tuple(sorted(n for n, count in zip(lengths, counts) for _ in range(count)))
        if shape in tried:
            continue
        tried.add(shape)
        order = _order(lengths, counts, lanes)
        if order is not None:
            return counts, order, float(tv), lanes, longest
    raise ValueError("no common one-step profile batch across approved layouts")


def plan(case, slots, configs):
    """Build a text-free selection from calibration slots or re-encoded native references."""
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
    counts, order, distance, lanes, longest = _select(loads, widths, configs)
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
    return dict(
        schema="switch-ascend-profile-batch/v1",
        planner_sha256=script_id("switch_ascend_profile_batch.py"),
        tokenizer_sha256=case["checkpoints"]["target"]["tokenizer_bundle_sha256"],
        cohort_sha256=digest(slots),
        settings_sha256=sorted(set(map(digest, configs))),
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
