"""Offline TP4 K64 split hypothesis. No serving path, replay, scores or IDs in choose().

Assume one solo prefill followed by a fully visible FIFO of short prompts, with
decode rows first. The greedy comparator is an input-only model, NOT observed A.
Only the old K64 classes are predicted, not numeric changes, tokens or marks.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import accumulate, combinations, product
import json
from pathlib import Path
import sys

WIDTH = 5120
LIMIT = 8064
BLOCK = 896
TRAIN = "1b7d5c191654b8713620329f449725e0b1207836bd812c60718303573aea82cc"
HOLD = "07f4f4f2f9ca2acdd73cde0e73e712456c3560bf0701e45540897688d797e308"


def classes_from(home):
    def sealed(name, pin):
        body = (home / name).read_bytes()
        if sha256(body).hexdigest() != pin:
            raise ValueError("unsealed K64 data")
        return json.loads(body)
    train = sealed("tw22-tree-audit.json", TRAIN)
    hold = sealed("tw22-hold-audit.json", HOLD)
    zones = train["calibration"]["zones"]
    if not (train["passed"] and hold["passed"] and hold["unique_exact_formula"] == "tp4_k64"
            and len(zones) == 12 and all(z["zone"] == i and len(z["trees"]) == 1
                                        for i, z in enumerate(zones))):
        raise ValueError("invalid calibration")
    keys = [z["trees"][0] for z in zones]
    return [keys.index(k) for k in keys]


def profile(chunks, classes):
    """Concatenate prompt-only K64 intervals in logical FIFO coordinates."""
    out = []
    offset = 0
    for rows, decode in chunks:
        if rows <= 0 or decode < 0:
            raise ValueError("empty chunk or negative reserve")
        n = rows + decode
        span = ((1280*n + 191)//192)*64
        for i, tag in enumerate(classes, 1):
            stop = (i//3)*1280*n + (i % 3)*span - decode*WIDTH
            if stop > 0:
                if out and out[-1][1] == tag:
                    out.pop()
                out.append((offset+stop, tag))
        offset += rows*WIDTH
        if out[-1][0] != offset:
            raise ValueError("bad class coverage")
    return tuple(out)


def different(a, b):
    """Disjoint half-open logical row ranges with any unequal element class."""
    if not a or not b or a[-1][0] != b[-1][0]:
        raise ValueError("unequal partitions")
    i = j = start = 0
    ranges = []
    while i < len(a):
        end = min(a[i][0], b[j][0])
        if a[i][1] != b[j][1]:
            lo, hi = start//WIDTH, (end+WIDTH-1)//WIDTH
            if ranges and lo <= ranges[-1][1]:
                lo = ranges.pop()[0]
            ranges.append((lo, hi))
        i += a[i][0] == end
        j += b[j][0] == end
        start = end
    return ranges


def count(ranges):
    return sum(hi-lo for lo, hi in ranges)


def choose(lengths, classes, budget=LIMIT):
    """Compare local worst logical drift over adjacent feasible cuts and MTP endpoints.

    Cuts count waiting requests, excluding the solo prompt. Step 2 has one
    active request. Step 3 has 0..cut+1 active requests. Reserve 2 per possible
    live request for feasibility. Score endpoints only (not a universal bound).
    """
    if not (1 <= len(lengths) <= 32 and all(type(n) is int and n > 0 for n in lengths)
            and len(classes) == 12 and all(type(c) is int for c in classes)
            and type(budget) is int and budget >= lengths[0]):
        raise ValueError("invalid lengths, budget or classes")
    result = dict(action=False, selected=None, greedy=None, scores={})
    if max(lengths) >= BLOCK:
        return dict(result, reason="possible_apc")
    ends = list(accumulate(lengths[1:], initial=0))
    total = ends[-1]
    if total+2 <= budget:
        return dict(result, reason="single_tail_step")
    variants = {}
    for c, left in enumerate(ends[1:-1], 1):
        right = total-left
        if left+2 <= budget and right+2*(c+1) <= budget:
            variants[c] = [profile(((left, d), (right, g)), classes)
                           for d, g in product((1, 2), (0, c+1, 2*(c+1)))]
    if not variants:
        return dict(result, reason="no_two_step_split")
    greedy = max(variants)
    if greedy != max(i for i, stop in enumerate(ends) if stop+2 <= budget):
        return dict(result, reason="greedy_needs_more_steps")
    scores = {}
    for cut, here in variants.items():
        scores[cut] = max(count(different(a, b)) for a, b in combinations(here, 2))
        if cut-1 in variants:
            edge = max(count(different(a, b)) for a, b in product(here, variants[cut-1]))
            scores[cut] = max(scores[cut], edge)
            scores[cut-1] = max(scores[cut-1], edge)
    winners = [c for c, s in scores.items() if s == min(scores.values())]
    selected = winners[0] if len(winners) == 1 else greedy
    reason = ("unique_improvement" if selected != greedy else
              "ambiguous" if len(winners) > 1 else "keep_greedy")
    return dict(action=selected != greedy, selected=selected, greedy=greedy,
                scores=scores, tail_rows=total, reason=reason)


def observed(lengths, steps, gap, budget):
    """Check that the aggregate trace admits this FIFO interpretation."""
    if gap or len(steps) < 2 or tuple(steps[0]) != (1, lengths[0], 0, 0):
        return None
    if tuple(steps[1][2:]) != (1, 2):
        return None
    pos = 1
    chunks = []
    for n, rows, active, decode in steps[1:]:
        if pos == len(lengths):
            if n or rows:
                return None
            continue
        if not (0 < n <= len(lengths)-pos and 0 <= active <= pos and active <= decode <= 2*active
                and rows+decode <= budget and sum(lengths[pos:pos+n]) == rows):
            return None
        pos += n
        chunks.append((rows, decode))
    return chunks if pos == len(lengths) else None


def evaluate(lengths, classes, plan, steps, gap, budget=LIMIT, slots=()):
    """Post-selection only. Test every step-3 reserve with observed step-2 decode=2."""
    if plan["selected"] is None:
        return dict(status=plan["reason"])
    chunks = observed(lengths, steps, gap, budget)
    if chunks is None:
        return dict(status="incompatible_geometry")
    ref = profile(chunks, classes)
    ends = list(accumulate(lengths[1:], initial=0))

    def measure(c):
        left, right = ends[c], ends[-1]-ends[c]
        deltas = [different(ref, profile(((left, 2), (right, d)), classes))
                  for d in range(2*(c+1)+1)]
        counts = list(map(count, deltas))
        by_slot = {}
        for slot in slots:
            if not 0 <= slot < len(lengths):
                raise ValueError("slot")
            lo, hi = (ends[slot-1], ends[slot]) if slot else (0, 0)
            arr = [sum(max(0, min(hi, b)-max(lo, a)) for a, b in ranges)
                   for ranges in deltas]
            by_slot[slot] = [min(arr), max(arr)]
        return dict(min_rows=min(counts), max_rows=max(counts), slots=by_slot)

    greedy = measure(plan["greedy"])
    choice = measure(plan["selected"]) if plan["action"] else greedy
    delta = choice["max_rows"] - greedy["max_rows"]
    return dict(status="compatible", observed_cut=steps[1][0], greedy=greedy, selected=choice,
                worst_delta=delta, outcome="better" if delta < 0 else "worse" if delta > 0 else "equal")


def inspect(l, review, home, focus=()):
    from capacity223 import OLD, STAGES, FINAL, check, digest, manifest, read
    from intake220 import batch_rows, stats
    classes = classes_from(home)
    check(digest(review) == FINAL, "MMLU seal")
    profiles = {}
    for key, ref in read(review)["profiles"].items():
        old = l.parent/OLD
        check(ref["indices"] == list(STAGES), "order")
        groups, losses, totals = {}, [], Counter()
        arms = {arm: Counter() for arm in "AB"}
        joint = Counter()
        for i, pin in zip(STAGES, ref["receipts"], strict=True):
            job = (l/"tw200-fill.Sf0MITCl" if i < 20 else
                   old/"tw180-release.PXYluumt" if i <= 95 else l/"tw195-resume.4gXHL2fW")
            part = job/key/f"part-{i:03d}"
            a, b = [read(part/(arm+".score.json")) for arm in "AB"]
            check(manifest(part, [a["owner"], b["owner"]]) == pin, "manifest")
            native = (old if i < 20 else job.parent)/a["owner"]/"native"
            plugin = job.parent/b["owner"]/"candidate"
            x = batch_rows(native, i, a["scored"])
            y = batch_rows(plugin, i, b["scored"])
            for p, q in zip(x, y, strict=True):
                file = native/f"batch-{p[0]:05d}"/"REQUEST.json"
                check(digest(file) == p[1] == q[1], "packet")
                lengths = list(map(len, read(file)["prompt"]))
                plan = choose(lengths, classes)
                label, rec, lost = stats(p, q)
                check(len(lengths) == rec["rows"], "width")
                totals.update(rec)
                groups.setdefault(plan["reason"], Counter()).update(rec)
                slots = {j: row["ordinal"] for j, row in enumerate(p[4])
                         if row["ordinal"] in lost or row["ordinal"] in focus}
                reports = {}
                for arm, packet in zip("AB", (p, q)):
                    r = evaluate(lengths, classes, plan, packet[2], packet[3], slots=slots)
                    reports[arm] = r
                    if plan["action"]:
                        acc = arms[arm]
                        acc[r.get("outcome", r["status"])] += 1
                        if r["status"] == "compatible":
                            for name in ("greedy", "selected"):
                                acc[name+"_same_cut"] += int(plan[name] == r["observed_cut"])
                                acc[name+"_max_rows"] += r[name]["max_rows"]
                                acc[name+"_min_rows"] += r[name]["min_rows"]
                            acc["tail_rows"] += plan["tail_rows"]
                if plan["action"]:
                    joint["/".join(r.get("outcome", "unknown") for r in reports.values())] += 1
                if slots:
                    losses.append(dict(index=i, first=p[0], slots=slots, lost=lost,
                                       change=label, plan=plan, arms=reports))
        check(totals["packets"] == 439 and totals["rows"] == 14042 and
              totals["changed"] == 14042-ref["exact"] and
              totals["lost"] == len(ref["frozen"]["lost"]), "coverage")
        profiles[key] = dict(groups=groups, total=totals, action_arms=arms,
                             action_joint_A_B=joint, losses_and_focus=losses)
    return dict(profiles=profiles, reference=FINAL, version="0.2.0", classes=classes,
                calibration=[TRAIN, HOLD], inferred=True, actual_arrival_known=False,
                formal=False, lossless=False, metric="predicted K64 logical prompt row differences",
                comparator="greedy full FIFO after solo vs selected, per arm, second decode=2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="JSON file or - for stdin. Keys: lengths, classes, optional budget")
    parser.add_argument("--focus", type=int, action="append", default=[], help="report-only ordinal")
    parser.add_argument("paths", nargs="*", type=Path, help="L review-mmlu.json tw22route")
    args = parser.parse_args()
    if args.input and not args.paths and not args.focus:
        data = json.loads(sys.stdin.read() if args.input == "-" else Path(args.input).read_bytes())
        result = choose(**data)
    elif not args.input and len(args.paths) == 3:
        result = inspect(*args.paths, focus=args.focus)
    else:
        parser.error("use --input JSON or L REVIEW K64 [--focus ORDINAL]")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
