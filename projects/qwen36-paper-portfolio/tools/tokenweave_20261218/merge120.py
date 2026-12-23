"""Screen a late O2 + Down0 collective on the pinned Q32 S43 clocks.

Read-only CPU model. Keep the two separate AddNorm consumers and all other
E durations, stream gaps and burst residuals. The optional optimistic Gate0
duration is borrowed from F, not a causal estimate. No Q64 or model credit.
"""
import argparse
from bisect import bisect_right
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

import pieces43

lib = pieces43.lib
PIN = "6c1493762254a3f8017ac760bc3e78c8bca5b36645750add27e6b5198c31a79a"
CLOCKS = ("burst_ms", "wall_ms")
SCREEN = .261
CONSUMERS = ((("gate", 2), ("down", 1), ("ar", 2)),
             (("q", 0), ("down", 2), ("ar", 3)),
             (("q", 1), ("q", 0), ("ar", 4)),
             (("q", 2), ("q", 1), ("ar", 5)))


def geometry(n, pieces):
    """Conditional S22 K64 only. Check both source maps, including split rows."""
    k = (n+576)//1152*384
    lib.need(7168 <= n <= 8064 and n % 2 == 0 and list(pieces) == [k,k,n-2*k],
             "unexpected pieces")
    def cuts(size):
        pitch = (1280*size+191)//192*64
        return [(j//3)*1280*size + (j%3)*pitch for j in range(13)]
    def zone(boundaries, row):
        x = row*5120
        j = bisect_right(boundaries, x)-1
        lib.need(0 <= j < 12 and (j == 11 or boundaries[j+2] >= x+5120), "crossing")
        return j, min(5120, boundaries[j+1]-x)
    m = k//12
    merged = cuts(n-k)
    dst = crossed = mismatches = 0
    for j in range(12):
        # Insert a Down0 run before the residual O2 run in each original zone.
        for size, begin, end in ((k,j*m,(j+1)*m),
                                 (n-2*k,(j*n+11)//12-2*j*m,
                                  ((j+1)*n+11)//12-2*(j+1)*m)):
            source = cuts(size)
            for row in range(begin, end):
                sig = zone(source, row)
                crossed += sig[1] < 5120
                mismatches += sig != zone(merged, dst)
                dst += 1
    lib.need(dst == n-k and not mismatches, "K64 signature drift")
    return dict(rows=dst, split_rows=crossed, mismatches=mismatches, conditional_K64=True)


def prepare(e, f):
    a, b = lib.nodes(e), lib.nodes(f)
    # lib.run already enforces full F serialization in production.
    gap = {key: start-max((a[p][1] for p in parents), default=0.)
           for key,(start,end,parents) in a.items()}
    gate = ("gate",0)
    credit = max(0., (a[gate][1]-a[gate][0])-(b[gate][1]-b[gate][0]))
    (x,y,z),(u,v,w) = e["comm"][2:4]
    lib.need(x <= y <= z and u <= v <= w, "negative collective subduration")
    return a, gap, credit, y-x+v-u, z-y, w-v


def project(plan, gate=False, extra=0., merge=True):
    """Positive extra is a tax per merged call, negative saves HCCL time only."""
    a, gap, credit, hccl, norm_o, norm_d = plan
    lib.need(isfinite(extra), "bad collective delta")
    end = {}
    for key,(start,stop,parents) in a.items():
        if merge and key == ("ar",2):
            continue
        if merge and key == ("ar",3):
            # Delay O2 while the main stream computes MLP0. Neither producer
            # can be consumed before it finishes. Keep both launch gaps.
            o_ready = max(end["o",2],end["ar",1])+gap["ar",2]
            joint = max(o_ready,end["down",0])+gap[key]
            end["ar",2] = joint+max(0.,hccl+extra)+norm_o
            end[key] = end["ar",2]+norm_d
            continue
        now = max((end[p] for p in parents),default=0.)+gap[key]
        lib.need(now >= -lib.EPS*len(a), "negative start")
        end[key] = now+(stop-start)-(credit if gate and key == ("gate",0) else 0.)
    # E's tail after Q2 is unchanged. Read waits from this rank's clock only.
    waits = {}
    for consumer,main,comm in CONSUMERS:
        before = max(0., a[comm][1]-a[main][1])
        after = max(0., end[comm]-end[main])
        waits["%s%d" % consumer] = after-before
    return a["q",2][1]-end["q",2], waits


def prepare_frame(records):
    lib.need(len(records)==4 and all(len(r["samples"])==14 and r["complete"] is True
             and r["rows"]==records[0]["rows"] for r in records), "frame coverage")
    groups = []
    for i in range(2,14):
        ranks = []
        for record in records:
            p = record["samples"][i]
            lib.need("".join(p["order"])==lib.ORDERS[(i-2)%4], "order")
            e,f = (p["values"][arm] for arm in "EF")
            lib.need(len(e["timeline"])==len(f["timeline"])==lib.N, "burst coverage")
            ranks.append((e, [prepare(x,y) for x,y in zip(e["timeline"],f["timeline"])]))
        groups.append(ranks)
    return groups


def screen(values):
    lib.need(len(values)==12 and all(isfinite(x) for x in values), "pairs")
    orders = {o:median(values[i::4]) for i,o in enumerate(lib.ORDERS)}
    wins = sum(x>1e-9 for x in values)
    return dict(median_ms=median(values), wins=wins, by_order_ms=orders,
                passes=median(values)>=SCREEN and wins>=7 and min(orders.values())>1e-9)


def estimate(groups, gate, extra):
    pairs = {c:[] for c in CLOCKS}
    waits = {}
    for group in groups:
        saved = []
        for _,plans in group:
            steps = [project(plan, gate, extra) for plan in plans]
            saved.append(sum(x for x,_ in steps))
            for _,w in steps:
                for key,val in w.items():
                    waits.setdefault(key,[]).append(val)
        for clock in CLOCKS:
            original = [e[clock] for e,_ in group]
            changed = [x-y for x,y in zip(original,saved)]
            lib.need(min(changed)>0, "nonphysical burst")
            pairs[clock].append((max(original)-max(changed))/lib.N)
    result = {c:screen(values) for c,values in pairs.items()}
    return dict(clocks=result, passes=all(s["passes"] for s in result.values()),
                delta_wait_ms={k:dict(median_ms=median(v), worst_ms=max(v),
                                      increased=sum(x>lib.EPS for x in v), count=len(v))
                               for k,v in waits.items()})


def analyze_frame(records, info):
    groups = prepare_frame(records)
    plans = [p for group in groups for _,steps in group for p in steps]
    hccl = [p[3] for p in plans]
    models = dict(merge_only=estimate(groups, False, 0.),
                  gate0=estimate(groups, True, 0.),
                  gate0_tax100us=estimate(groups, True, .1),
                  gate0_free_hccl=estimate(groups, True, -max(hccl)))
    # A uniform delta applies per rank and invocation. The critical rank
    # and critical path may change. The predicate is monotone in this tax.
    limit = None
    if models["gate0_free_hccl"]["passes"]:
        lo,hi = -max(hccl), 1.
        while estimate(groups, True, hi)["passes"]:
            hi *= 2.
            lib.need(hi <= 8192., "unbounded projection")
        while hi-lo > .0005:
            mid = (lo+hi)/2
            if estimate(groups, True, mid)["passes"]:
                lo = mid
            else:
                hi = mid
        limit = dict(passing_ms=lo, failing_ms=hi)
    return dict(rows=info["rows"], pieces=info["pieces"],
                geometry=geometry(info["rows"],info["pieces"]),
                median_hccl_sum_ms=median(hccl), median_gate0_credit_ms=median(p[2] for p in plans),
                gate0_extra_limit=limit, models=models)


def run(d):
    owner = d.parent/"tw43-c1.NoiAPGH6"
    audit = d/"tw43-check.ZkyfGGwb"/"audit.json"
    check = pieces43.analyze(owner, audit, PIN)
    doc = lib.read(audit, PIN)
    ranks = [lib.read(owner/"results"/f"rank-{i}.json",sha)["frames"][4:]
             for i,sha in enumerate(doc["ranks_sha256"])]
    frames = [analyze_frame(records,info) for records,info in zip(zip(*ranks),check["frames"])]
    all_pass = {name:all(f["models"][name]["passes"] for f in frames)
                for name in frames[0]["models"]}
    if not all_pass["gate0_free_hccl"]:
        verdict = "stop_even_free_joint_hccl_fails"
    elif not all_pass["gate0"]:
        verdict = "defer_until_joint_hccl_saving_proven"
    elif not all_pass["gate0_tax100us"]:
        verdict = "defer_until_pack_and_gate_cost_proven"
    else:
        verdict = "consider_short_probe_only"
    files = [Path(p) for p in (__file__,lib.__file__,pieces43.__file__)]
    return dict(owner=owner.name, audit_sha256=PIN, source_sha256={p.name:sha256(p.read_bytes()).hexdigest()
                for p in files}, scope="Q32_S43_only", screen_ms=SCREEN, frames=frames,
                all_frames_pass=all_pass, decision=verdict, projected_only=True,
                wall_residual_held_constant=True, gate0_f_credit_is_hypothetical=True,
                measured_pack_cost=False, measured_peak_memory=False, measured_merged_numerics=False,
                cross_rank_rendezvous_recomputed=False, universally_bounded=False,
                formal=False, model_claim=False, q64_measured=False)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("D",type=Path)
    print(json.dumps(run(cli.parse_args().D),sort_keys=True,allow_nan=False))
