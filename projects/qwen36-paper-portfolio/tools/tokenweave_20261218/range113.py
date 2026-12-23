"""S113. Conditional row intervals for the S106 Q64 position-zero anchors.

python3 -B range113.py D beside the S106 readers, on the evidence host.
No sends, scheduler edits, model execution or generation of a replay order.
"""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace as NS

import tree106 as t
from first57 import MEASURED, LENGTH, need, pinned


SOURCE = "tw106-trees.kRkd1HQ2"
PIN = "02ffb968615124786a3371cff70fc78fbe2bcae24bf6d9a59f76895012b20139"


class Bands:
    def __init__(self, trees, classes):
        self.trees, self.classes = trees, classes

    def signature(self, row, height):
        need(0 <= row < height <= 8064, "row outside matrix")
        return tuple(self.trees.signature(dict(local=row, length=height), self.classes))

    @lru_cache(maxsize=128)
    def runs(self, height):
        # Enumerate all row offsets including rows straddling a tree boundary.
        # Equal labels in disjoint spans must not become one tolerance interval.
        runs = []
        for i in range(height):
            signature = self.signature(i, height)
            if not runs or runs[-1][2] != signature:
                runs.append((i, i, signature))
            else:
                runs[-1] = (runs[-1][0], i, signature)
        return tuple(runs)

    def intervals(self, height, limit, sig):
        need(0 <= limit < height, "invalid row limit")
        return [(lo, min(hi, limit)) for lo, hi, label in self.runs(height)
                if label == sig and lo <= limit]


def nearest(intervals, row):
    return min((max(lo-row, row-hi, 0) for lo, hi in intervals), default=None)


def zero(side, key, bands):
    first = side.first[key]
    start, q, slot, row, total, width = first["history"][0]
    peers = first["peers"][0]
    loc = side.proj[key, 0]["loc"]
    need(start == 0 and 0 <= slot < width == len(peers)
         and tuple(peers[slot][:3]) == (first["prompt"], 0, q)
         and sum(p[2] for p in peers) == total
         and (slot, row, q, start, total) == tuple(loc[k] for k in ("slot", "row", "q", "start", "total")),
         "initial prompt placement")
    pref = sum(p[2] for p in peers[:slot] if p[1] < LENGTH)
    dec = sum(p[2] for p in peers[:slot] if p[1] >= LENGTH)
    height = total if loc["split"] else loc["length"]
    need(pref+dec == row and row+q <= total <= height and q > 0, "row identity")
    sig = bands.signature(row, height)
    need(sig == bands.signature(loc["local"], loc["length"]), "split no longer preserves signature")
    (lo, hi), = [r for r in bands.intervals(height, total-1, sig) if r[0] <= row <= r[1]]
    return NS(key=key, height=height, total=total, q=q, row=row, sig=sig, pref=pref, dec=dec,
              worker=first["worker"]+1, submit=t.a.submit(side).index(key)+1,
              limit=total-q, lo=lo, hi=hi, slot=slot, step=loc["step"], split=loc["split"])


def summarize(values):
    good = [i for i in values if i is not None]
    return dict(n=len(good), unavailable=len(values)-len(good),
                min=min(good, default=None), median=median(good) if good else None,
                max=max(good, default=None))


def crossed(x, y, bands):
    """Vary the row alone or the matrix height alone, without any inference."""
    def test(row, target):
        if row >= target.total:
            return "outside"
        return "same" if bands.signature(row, target.height) == x.sig else "changed"

    change = test(y.row, x), test(x.row, y)
    return dict(row_only=change[0], height_only=change[1],
                old_row_fits_new_chunk=x.row <= y.limit, new_row_fits_old_chunk=y.row <= x.limit,
                any_row=nearest(bands.intervals(y.height, y.total-1, x.sig), y.row),
                whole_chunk=nearest(bands.intervals(y.height, y.limit, x.sig), y.row))


def placement(s):
    return dict(step=s.step, worker=s.worker, submit=s.submit, slot=s.slot, preceding_prefill=s.pref,
                preceding_decode=s.dec, row=s.row, logical_rows=s.total, effective_rows=s.height, q=s.q,
                same_tree_inclusive=[s.lo, s.hi], signed_slack=[s.lo-s.row, s.hi-s.row],
                fixed_chunk_signed_slack=[s.lo-s.row, min(s.hi, s.limit)-s.row])


def compare(left, right, bands, expected):
    a = {k: zero(left, k, bands) for k in MEASURED}
    b = {k: zero(right, k, bands) for k in MEASURED}
    xs = sorted(a.values(), key=lambda v: v.worker)
    ys = sorted(b.values(), key=lambda v: v.worker)
    need([v.worker for v in xs] == [v.worker for v in ys] == list(range(1, 33)), "rank domain")
    rank_change = [i for i, (x, y) in enumerate(zip(xs, ys), 1) if x.sig != y.sig]
    worker_move = [i for i, (x, y) in enumerate(zip(xs, ys), 1) if x.key != y.key]
    same = Counter()
    changes, origins, where, overlap = Counter(), Counter(), Counter(), Counter()
    moves, chunks, left_slack, right_slack, steps = [], [], [], [], []
    examples = {}
    for k in MEASURED:
        x, y = a[k], b[k]
        u, v = left.proj[k, 0], right.proj[k, 0]
        need(u["inputs"] == v["inputs"] and u["local_sums"] == v["local_sums"] and
             (u["reduced"] == v["reduced"]) == (x.sig == y.sig), "historical anchor drift")
        move = crossed(x, y, bands)
        changed = x.sig != y.sig
        need((move["any_row"] == 0) == (move["whole_chunk"] == 0) == (not changed), "distance")
        for col in ("submit", "worker", "slot", "row", "q", "height", "pref", "dec"):
            if getattr(x, col) == getattr(y, col):
                same[col] += 1
                overlap[col] += int(changed)
        left_slack.append(x.row-x.lo)
        right_slack.append(x.hi-x.row)
        if changed:
            changes[move["row_only"]+"/"+move["height_only"]] += 1
            origins["prefill+decode" if x.pref != y.pref and x.dec != y.dec else
                    "prefill" if x.pref != y.pref else "decode" if x.dec != y.dec else "neither"] += 1
            where["moved_request" if x.worker != y.worker else "same_rank"] += 1
            where["both_crosses_fit"] += int(move["old_row_fits_new_chunk"] and move["new_row_fits_old_chunk"])
            moves.append(move["any_row"])
            chunks.append(move["whole_chunk"])
            steps.append(abs(y.row-x.row))
        if k in ("request-30", "request-04", "request-01"):
            examples[k] = dict(left=placement(x), right=placement(y), changed=changed, **move)
    need(len(moves) == expected, "S106 count disagreement")
    return dict(position_zero_tree_changes=len(moves), same_field_counts=dict(same),
                tree_changes_among_same_field=dict(overlap), changes=where,
                row_only_slash_height_only=changes, changed_preceding_rows=origins,
                source_slack_all=dict(left=summarize(left_slack), right=summarize(right_slack)),
                changed_only=dict(observed_abs_distance=summarize(steps), nearest_any_row=summarize(moves),
                                  nearest_with_whole_chunk=summarize(chunks)),
                rank_geometry=dict(same_tree=32-len(rank_change), first_tree_change=next(iter(rank_change), None),
                                   same_key=32-len(worker_move), first_key_change=next(iter(worker_move), None),
                                   same_row=sum(x.row == y.row for x, y in zip(xs, ys)),
                                   same_height=sum(x.height == y.height for x, y in zip(xs, ys))),
                examples=examples)


def run(d):
    archived = pinned(d/SOURCE/"report.json", PIN)
    pinned(Path(t.__file__), "819d3a3272fc132e17d7c35408848b2644805529eeafb6c377b28c3fbcca75cf")
    trees, classes, c, n, b = t.load(d)
    raw = t.compare(trees, classes, c, n, b)
    need((json.dumps(raw, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode() == archived,
         "S106 replay")
    bands = Bands(trees, classes)
    out = {}
    for name, x, y in (("native38_B71", n, b), ("native27_native38", c, n), ("native27_B71", c, b)):
        comp = compare(x, y, bands, raw[name]["at_zero"]["first_difference_all_reduce"])
        if name != "native38_B71":
            del comp["examples"]
        out[name] = comp
    return dict(s106_reproduced=True, diagnostic_only=True, formal=False, numerical_gate_passed=False,
                performance_credit=False, causal_attribution=False, new_inference=False, **out,
                scope="Q64 prompt position 0. S22 calibrated TP4 K64 signatures. Rows zero-based, ranks one-based.",
                limits="Row and width substitutions are conditional geometry, not service results or valid schedules.",
                heights="Unsplit uses observed effective height. Split uses signature-checked logical batch height.",
                distances="Nearest row in right matrix with left signature. Whole-chunk bound also fits right q.",
                rank_geometry_scope="Different prompts can occupy a rank. No output comparison by rank.")


def main():
    try:
        need(len(sys.argv) == 2, "one evidence root")
        print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True,
                         allow_nan=False, separators=(",", ":")))
        return 0
    except Exception as exc:
        trace = exc.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        print(json.dumps(dict(status="incomplete_evidence", formal=False, error=type(exc).__name__,
                              line=trace.tb_lineno, source=Path(trace.tb_frame.f_code.co_filename).name)))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
