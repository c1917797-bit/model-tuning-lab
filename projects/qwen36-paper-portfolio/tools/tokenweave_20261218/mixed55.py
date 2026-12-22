"""Price a GDN overlap proposal against sealed four-rank mixed cycles.

In the 0.30.0 GDN prefill path the speculative convolution and recurrence
finish before FLA starts. With unchanged durations, two independent branches
cannot hide more than half of their combined time, or more than *all* the
time before FLA. Common work only makes this envelope more optimistic.
This does not certify independence, authorize a stream, or predict throughput.
"""
import json
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

PIN64 = "c33b08ad96fa1e669d68e904556e0855ea57f17af1e2d74ae7e58658bdd4fefa"
GDN = "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed"


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def layer(e, i):
    a, b, d, z = [e[f"{i}/{x}"] for x in
                  ("gdn.start", "fla.start", "fla.end", "gdn.end")]
    need(all(isfinite(t) for t in (a,b,d,z)) and 0 <= a <= b < d <= z <= e["done"] + .002,
         "GDN event order")
    # Include post-FLA state writeback in the window. All shared setup,
    # non-spec convolution and merging are free to overlap in this model.
    return min(b - a, (z - a) * .5)


def sample(rows, metrics, stat):
    need(len(rows) == len(metrics) == 4, "incomplete TP4")
    whole = [m["whole"] for m in metrics]
    need(all(e["done"] == w and w > 0 for e, w in zip(rows, whole)), "time domain")
    rank = max(range(4), key=whole.__getitem__)
    need(stat["slow_rank"] == rank and metrics[rank] == stat["slow_rank_ms"], "sample drift")
    caps = [sum(layer(e, i) for i in (3,4,5)) for e in rows]
    remain = [w - c for w, c in zip(whole, caps)]
    slow = max(range(4), key=remain.__getitem__)
    need(min(remain) > 0, "overlapping cycles")
    return dict(slow_rank=rank, after_rank=slow, rows=stat["n"], whole_ms=whole[rank],
                gdn_ms=metrics[rank]["gdn"], fla_ms=metrics[rank]["fla"],
                any_branch_ms=whole[rank] - remain[slow],
                only_7168_ms=whole[rank] - remain[slow] if 7168 < stat["n"] <= 7232 else 0.)


def summarize(records, steps, previous, gap):
    need(records and steps > 0 and gap > 0 and previous > gap, "invalid budget")
    def bound(key):
        ms = mean(r[key] for r in records)
        sec = ms * 15 * steps / 1000
        return dict(per_cycle_ms=ms, per_hit_ms=ms*15, extrapolated_s=sec,
                    fraction_of_gap=sec/gap, fraction_of_previous_time=sec/previous)
    return dict(samples=records, hits=steps, historical_gap_s=gap,
                all_shapes=bound("any_branch_ms"), possible_7168=bound("only_7168_ms"),
                critical_gdn_ms=mean(r["gdn_ms"] for r in records),
                critical_fla_ms=mean(r["fla_ms"] for r in records))


def reopen(d, gdn):
    import budget35 as old
    c = old.c
    c.read(gdn, GDN)
    out = {}
    for q32 in (True, False):
        name = "Q32" if q32 else "Q64"
        proof = old.budget32(d) if q32 else old.budget(d, PIN64)
        path = "tw29-cyclec32-audit.json" if q32 else "tw29-cyclec35-recovered.json"
        doc = json.loads(c.read(d / "tw19wd" / path, proof["audit"]))
        info = (doc["extra"] if q32 else doc)["probe"]
        clock = c.cycle32.summarize if q32 else old.z.readers()[1]
        owner = d.parent / doc["owner"]
        need(proof["owner"] == owner.name and owner.parent == d.parent and not owner.is_symlink()
             and (owner/"exit_code").read_text().strip() == "0", "owner")
        root = owner / "Bobs" / "q38_overlap29"
        stats = info["samples"]
        logs = []
        for i, pin in enumerate(info["rank_sha256"]):
            raw = json.loads(c.read(root / f"rank-{i}.json",pin))
            need(raw["rank"] == i and raw["physical"] == i+2 and len(raw["frames"]) == len(stats)
                 and [x["n"] for x in raw["frames"]] == [x["n"] for x in stats], "rank")
            logs.append([x["ms"] for x in raw["frames"]])
        need(len(logs) == 4 and len(stats) == (4 if q32 else 8), "sample count")
        rec = [sample(rows,[clock(x) for x in rows],s) for rows,s in zip(zip(*logs),stats)]
        options = (68,16384/146.2354,16.765) if q32 else (269,16384/42.8187,49.376)
        out[name] = dict(summarize(rec,*options), audit=proof["audit"], owner=owner.name)
    return dict(out, gdn=GDN, formal=False, performance_credit=False, scope=(
        "Fixed device durations and waits. Extrapolation assumes the archived C cycles "
        "repeat across hits. The 7168 shape filter is necessary only, not coverage. "
        "No state safety, stream independence, or end-to-end claim."))


if __name__ == "__main__":
    print(json.dumps(reopen(*map(Path,sys.argv[1:])), sort_keys=True, allow_nan=False))
