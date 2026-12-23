"""S98. Sensitivity of S78 same-d nearest generation-step comparisons.

Run python3 -B match98.py "$D" on the evidence host, without a model or NPU.
Each arm and tier keeps its own engine clock. Rebuild S78 before changing
the assignment. Differences describe matched steps only, never graph hits,
causal savings, a throughput measurement or a numerical gate.
"""
from collections import defaultdict
import json
from math import fsum
from pathlib import Path
import re
import sys

import residual78 as r
from q64_audit import check

SOURCE = "d90b4e8032a7df5ba445eca0b9e58c8514e4b7cbe155931b2a33c9ca0b343a60"
REPORT = "9c4c2e192bda57f52f5c7e4e2b964135e37921482fd8ce4ea3844f17009dd845"
WINDOWS = (1, 2, 4, None)


def optimal(left, right, radius):
    """Sorted engine IDs only. No timing is used for assignment.

    With absolute distances a crossing can be uncrossed without increasing
    either the total or maximum distance. Prefix DP can thus skip either
    endpoint or pair both. Resolve equal scores by earliest list of pairs.
    """
    check(radius is None or (type(radius) is int and radius > 0), "radius")
    check(all(list(seq) == sorted(set(seq)) for seq in (left, right))
          and not set(left).intersection(right), "unordered or duplicate step")
    prev = [(0, 0, ())] * (len(right)+1)
    for i in left:
        row = [prev[0]]
        for k, j in enumerate(right):
            best = min(row[-1], prev[k+1])
            distance = abs(i-j)
            if radius is None or distance <= radius:
                count, cost, pairs = prev[k]
                best = min(best, (count-1, cost+distance, pairs+((i, j),)))
            row.append(best)
        prev = row
    return prev[-1][2]


def summarize(obs, ref, pairs):
    """obs/ref map step to (d,g,ms) for pure generation in one arm."""
    pairs = sorted(pairs)
    left = {i for i, j in pairs}
    right = {j for i, j in pairs}
    check(len(left) == len(right) == len(pairs) and left <= obs.keys() and right <= ref.keys()
          and all(obs[i][0] == ref[j][0] for i, j in pairs), "invalid reference reuse or d")
    distances = [abs(i-j) for i, j in pairs]
    unmatched = sorted(obs.keys()-left)
    observed = fsum(obs[i][2] for i, j in pairs)/1000
    reference = fsum(ref[j][2] for i, j in pairs)/1000
    return dict(count=len(pairs), pairs=pairs, unmatched_steps=unmatched,
                unmatched_s=fsum(obs[i][2] for i in unmatched)/1000,
                all_single_count=sum(obs[i][0] == obs[i][1] for i in left),
                total_distance=sum(distances), max_distance=max(distances, default=None),
                observed_s=observed, reference_s=reference,
                conditional_saved_s=observed-reference if pairs else None)


def sensitivity(tail, arm, original):
    check(r.census(tail, arm) == original, "S78 census drift")
    obs, ref = {}, {}
    strata = defaultdict(lambda: ([], []))
    for i, p, c, d, g, ms in tail:
        if p:
            continue
        full = g == 2*d
        (ref if full else obs)[i] = (d, g, ms)
        strata[d][int(full)].append(i)
    prior = [(i, j) for group in original["groups"]
             for i, j in zip(group["matched_steps"], group["reference"]["steps"])]
    greedy = summarize(obs, ref, prior)
    for k in ("count", "observed_s", "reference_s", "conditional_saved_s"):
        check(greedy[k] == original["matched"][k], "S78 greedy mismatch")
    windows = {}
    for limit in WINDOWS:
        name = "unbounded" if limit is None else str(limit)
        pairs = [pair for a, b in strata.values() for pair in optimal(a, b, limit)]
        result = summarize(obs, ref, pairs)
        check(limit is None or (result["max_distance"] or 0) <= limit, "window exceeded")
        # Compare changed references on identical support separately from
        # changes in which steps could be paired at all.
        old, new = dict(prior), dict(pairs)
        common = old.keys() & new.keys()
        result.update(common_with_s78=len(common),
                      delta_on_common_s=(fsum(ref[old[i]][2]-ref[new[i]][2]
                                              for i in sorted(common))/1000 if common else None))
        windows[name] = result
    counts = [x["count"] for x in windows.values()]
    check(counts == sorted(counts) and counts[-1] == greedy["count"]
          and windows["unbounded"]["total_distance"] <= greedy["total_distance"],
          "coverage or distance regression")
    return dict(log_sha256=arm["log_sha256"], non_full_steps=len(obs),
                all_single_steps=sum(d == g for d, g, ms in obs.values()),
                greedy=greedy, windows=windows)


def read(d):
    d = Path(d).resolve(strict=True)
    r.checked(Path(r.__file__), SOURCE)
    old = r.read(d)
    receipt = r.checked(d/"tw78-geometry.exwLf521"/"report.json", REPORT)
    check((json.dumps(old, sort_keys=True, allow_nan=False)+"\n").encode() == receipt,
          "S78 report drift")
    s65 = json.loads(r.checked(d/"tw65-budget.G2ooYd9s"/"report.json", r.S65))
    result = dict(s65_sha256=r.S65, s78_sha256=REPORT, formal=False, new_inference=False,
                  numerical_admission=False, causal_attribution=False, graph_hits_observed=False,
                  model_claim=False, throughput_claim=False,
                  method="Pure generation, g<2d (including all-single) vs g=2d in the same arm "
                         "and tier at equal d. Within each absolute engine-step radius maximize "
                         "count, minimize total distance, then earliest ordered pairs. No reuse. "
                         "delta_on_common_s is new minus greedy contrast for shared targets only. "
                         "Hypothetical remaining budget holds all other costs fixed, no extrapolation.")
    for n in (32, 64):
        key = "Q"+str(n)
        pair = s65[key]
        out = {}
        for role, (folder, pin) in zip(("A", "B"), r.w.SOURCES[n]):
            arm = pair[role]
            log = r.checked(d.parent/folder/"server.stdout", pin).decode("utf-8", "replace")
            rows = [tuple(map(int, m[:5]))+(float(m[5]),) for m in re.findall(r.w.q.PATTERN, log)]
            out[role] = sensitivity(rows[-arm["steps"]:], arm, old[key][role])
        gap = pair["remaining_s"]
        cycles = 15*pair["B"]["counts"]["mixed_large_even"]
        check(cycles > 0 and gap == old[key]["budget"]["remaining_s"], "S65 budget")
        out.update(remaining_s=gap, mixed_cycles=cycles)
        for record in [out["B"]["greedy"], *out["B"]["windows"].values()]:
            delta = record["conditional_saved_s"]
            record.update(conditional_remaining_s=None if delta is None else gap-delta,
                          required_mixed_ms_per_cycle=None if delta is None else (gap-delta)*1000/cycles)
        result[key] = out
    return result


if __name__ == "__main__":
    check(len(sys.argv) == 2, "one original D path required")
    print(json.dumps(read(sys.argv[1]), sort_keys=True, allow_nan=False))
