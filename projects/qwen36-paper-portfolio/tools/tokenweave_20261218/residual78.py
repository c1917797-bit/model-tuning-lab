"""S78. Offline S65 generation-step census. Run with the original D argument.

The log counts are aggregate geometry, never a proof of graph hits, a device
timer, a CPU stall attribution or a same-state counterfactual. Native per-step
MTP1 width 1..2 and no replayed prompt rows are the S65 assumptions.
"""
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import re
import sys

import wall65 as w
from q64_audit import check

S65 = "7e3b24bfbaf5b237caac872d855b4c09ec23c4dec3c48d2ca8daf6d8b7cd09a2"
LIB = "24e465c55c17bf2c1c949df8389ce5a98812b113486942850e91764c1880c6f5"


def checked(path, pin):
    check(path.is_file() and path.resolve(strict=True)==path, "missing or linked S65 file")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest()==pin, "S65 source drift "+path.name)
    return raw


def summary(items):
    values = [ms for i, ms in items]
    return dict(count=len(items), steps=[i for i, ms in items],
                mean_ms=fsum(values)/len(items) if items else None, seconds=fsum(values)/1000)


def census(tail, arm):
    check(len(tail)==arm["steps"] and tail and tail[0][0]==arm["first_step"]
          and tail[-1][0]==arm["last_step"], "S65 step window")
    buckets, refs = defaultdict(list), defaultdict(list)
    other, full, later = [], [], []
    for expected, (i,p,c,d,g,ms) in enumerate(tail,arm["first_step"]):
        check(i==expected and 0 < p+d <= 32 and 0 < c+g <= 8064 and
              p>=0 and c>=p and bool(p)==bool(c) and 0<=d<=g<=2*d and
              isfinite(ms) and ms>0, "S65 frame")
        if p:
            continue
        if g == 2*d:
            full.append((i,ms))
            refs[d].append((i,ms))
            continue
        key = (d,g,2*d-g)
        if buckets[key]:
            later.append((i,ms))
        buckets[key].append((i,ms))
        other.append((i,ms))
    for label, rows in (("decode_other",other),("decode_2x",full)):
        check(len(rows)==arm["counts"][label], "S65 phase count")
        w.close(summary(rows)["seconds"],arm["seconds"][label])
    w.close(summary(full)["seconds"]+summary(other)["seconds"],arm["decode_s"])

    # Match in engine order, without reusing a reference in any other group.
    # This is descriptive only. Context, draft and active slots can differ.
    todo = {d:list(rows) for d,rows in refs.items()}
    paired = {}
    for i,p,c,d,g,ms in tail:
        if p or g==2*d or not todo.get(d):
            continue
        pool = todo[d]
        nearest = min(pool,key=lambda x:(abs(x[0]-i),x[0]))
        pool.remove(nearest)
        paired[i] = nearest
    groups = []
    for (d,g,singles),rows in sorted(buckets.items()):
        matched = [(i,ms) for i,ms in rows if i in paired]
        groups.append(dict(d=d,g=g,single_rows=singles,double_rows=g-d,
                           all_single=singles==d, **summary(rows), repeats=len(rows)-1,
                           same_d_full_count=len(refs[d]),
                           matched_steps=[i for i,ms in matched],
                           reference=summary([paired[i] for i,ms in matched]),
                           matched_seconds=summary(matched)["seconds"]))
    def matched_info(rows):
        chosen = [(i,ms) for i,ms in rows if i in paired]
        obs = summary(chosen)
        ref = summary([paired[i] for i,ms in chosen])
        return dict(count=len(chosen),unmatched_count=len(rows)-len(chosen),
                    observed_s=obs["seconds"], reference_s=ref["seconds"],
                    conditional_saved_s=obs["seconds"]-ref["seconds"] if chosen else None)
    return dict(steps=arm["steps"], wall_s=arm["wall_s"], log_sha256=arm["log_sha256"],
                full_q2=dict(count=len(full),seconds=summary(full)["seconds"],
                             mean_ms=summary(full)["mean_ms"]),
                non_full_q2=summary(other), groups=groups, unique_geometries=len(groups),
                repeated_geometries=sum(x["repeats"]>0 for x in groups),
                singleton_geometries=sum(x["repeats"]==0 for x in groups),
                after_first_per_geometry=summary(later),
                matched=matched_info(other), matched_after_first=matched_info(later))


def budget(a,b,gap):
    target = a["wall_s"]/1.30
    w.close(b["wall_s"]-target,gap)
    check(gap>0, "S65 goal drift")
    def scenario(seconds):
        if seconds is None:
            return None
        after = b["wall_s"]-seconds
        check(after>0, "bad hypothetical wall")
        return dict(conditional_saved_s=seconds, wall_s=after,
                    conditional_gain_vs_A_pct=100*(a["wall_s"]/after-1),
                    remaining_s=after-target)
    total = b["non_full_q2"]
    return dict(goal_wall_s=target, remaining_s=gap,
                required_pct_of_non_full_q2=100*gap/total["seconds"] if total["seconds"] else None,
                required_ms_per_non_full_q2=1000*gap/total["count"] if total["count"] else None,
                zero_cost_all_non_full_q2=scenario(total["seconds"]),
                zero_cost_after_first_per_geometry=scenario(b["after_first_per_geometry"]["seconds"]),
                matched_same_d_only=scenario(b["matched"]["conditional_saved_s"]),
                matched_same_d_after_first_only=scenario(b["matched_after_first"]["conditional_saved_s"]))


def read(d):
    d = Path(d).resolve(strict=True)
    checked(Path(w.__file__),LIB)
    old = json.loads(checked(d/"tw65-budget.G2ooYd9s"/"report.json",S65))
    check(w.read(d)==old, "S65 report drift")
    out = dict(s65_sha256=S65, formal=False, new_inference=False, model_claim=False,
               graph_hits_observed=False, causal_attribution=False, numerical_admission=False,
               units="Engine iteration IDs as logged. Time in seconds unless marked ms.",
               interpretation="Same-arm same-d nearest unused full Q2 comparator, visit in step "
               "order, earlier wins ties. No extrapolation. Geometry repetition after the first "
               "is optimistic coverage only. No proof of same slots, order, graph or saving.")
    for n in (32,64):
        key="Q"+str(n)
        pair=old[key]
        arms={}
        for role,(name,pin) in zip(("A","B"),w.SOURCES[n]):
            arm = pair[role]
            check(arm["log_sha256"]==pin, "different S65 log")
            log = checked(d.parent/name/"server.stdout",pin).decode("utf-8","replace")
            rows = [tuple(map(int,m[:5]))+(float(m[5]),) for m in re.findall(w.q.PATTERN,log)]
            arms[role]=census(rows[-arm["steps"]:],arm)
        out[key]=dict(**arms,budget=budget(arms["A"],arms["B"],pair["remaining_s"]))
    return out


if __name__=="__main__":
    print(json.dumps(read(sys.argv[1]),sort_keys=True,allow_nan=False))
