"""TokenWeave handoff from attention/GDN to the next O in the C-cycle traces.

Each rank is replayed with fixed operation times, zero extra resource cost
and no inter-rank feedback. Keep the actual O0 O1 O2 MLP0 ... Q2 issue
order, the two ordered streams, all six waits, and the final O-piece barrier.
The 5 -> 6 transition is unobserved, so even the entire last GDN duration
is granted as a saving. These are isolated relaxations, never model timings.
"""
import json
from pathlib import Path
from statistics import mean
import sys

import pipeline38 as p
from critical33 import read, check
from tri21_flow import width
import wall65

CASES = ("zoned", "contiguous", "early_two")


def boundaries(n):
    k = width(n)
    check(7168<=n<=8064 and n%2==0 and 0<2*k<n and k%12==0, "rows")
    # Same 12-zone layout as cross26._cross_runs. The first two runs in
    # every zone contribute k/12 rows each. No tensor or permutation upload.
    m = k//12
    start = [(j*n+11)//12 for j in range(13)]
    check(all(b-a>2*m for a,b in zip(start,start[1:])), "zone")
    return dict(zoned=(start[11]+m, start[11]+2*m, n),
                contiguous=(k,2*k,n), early_two=(0,0,n))


def replay(e, layer, release):
    """Time saved at the end of one successor layer's projections.

    release[j] = how long before O.0 the producer allows O.j to start.
    A negative shift is forbidden. When O.2 starts late enough that its
    inputs already exist, retain the lead only up to the original O.2
    start offset. No O.2 may move before the final row is available.
    """
    check(len(release)==3 and release[0]>=release[1]>=release[2]==0, "release")
    def time(name):
        return e[f"{layer}/{name}"]
    first = time("o.0.start")
    shift = release[0]
    comm = []
    for j in range(9):
        op = ("o","mlp","q")[j//3]+"."+str(j%3)
        if j<3:
            shift = min(shift,time(op+".start")-first+release[j])
        else:
            wait = time(f"wait.{j-3}.start")
            dep, advance = comm[j-3]
            shift = max(wait,dep) - max(wait-shift,dep-advance)
        if j<6:
            prod = time(op+".end")
            prev, lead = comm[-1] if comm else (float("-inf"),0.)
            # Let the first HCCL issue as early as its producer allows.
            advance = max(prev,prod) - max(prev-lead,prod-shift)
            comm.append((time(f"ar{1+j//3}.{j%3}.end"),advance))
        check(-1e-6<=shift<=release[0]+1e-6,"advance outside producer")
    return max(0., shift)


def ranks(ms, n):
    layout = boundaries(n)
    saved = dict.fromkeys(CASES,0.)
    all_work = 0.
    for i in range(2,6):
        label = "attention" if i==2 else f"{i}/gdn"
        work = ms[label+".end"]-ms[label+".start"]
        check(work>0,"duration")
        all_work += work
        if i==5:
            saved = {k:v+work for k,v in saved.items()}
            break
        check(replay(ms,i+1,(0.,0.,0.))<1e-6,"baseline")
        for key,ends in layout.items():
            # For the two prefix scenarios only: single logical row stream
            # with uniform time; exact rows, no rounding to causal blocks.
            # early_two drops this assumption, granting arbitrary readiness
            # of the first two pieces from the start of the entire core.
            release = tuple(work*(n-last)/n for last in ends)
            saved[key] += replay(ms,i+1,release)
    check(0<=saved["zoned"]<=saved["contiguous"]+1e-6 and
          saved["contiguous"]<=saved["early_two"]+1e-6 and
          saved["early_two"]<=all_work+1e-6, "unordered")
    return saved


def screen(d, key, budget):
    # Reuse the pinned validation of event inventory, clocks and rank geometry.
    rows, prior = p.samples(d,key)
    short = key=="Q32"
    name, pin = (("tw29-cyclec32-audit.json",p.AUDIT32) if short else
                 ("tw29-cyclec35-recovered.json",p.AUDIT64))
    report = json.loads(read(d/"tw19wd"/name,pin))
    meta = (report["extra"] if short else report)["probe"]
    root = d.parent/prior["owner"]/"Bobs"/"q38_overlap29"
    logs = [json.loads(read(root/f"rank-{i}.json",h))["frames"]
            for i,h in enumerate(meta["rank_sha256"])]
    check(len(logs)==4 and len(rows)==(4 if short else 8), "trace coverage")
    out = []
    for j, row in enumerate(rows):
        frame = [x[j]["ms"] for x in logs]
        n = row["rows"]
        whole = [ms["done"]-ms["2/begin"] for ms in frame]
        check(abs(max(whole)-row["whole_ms"])<1e-5, "boundary")
        saved = [ranks(ms,n) for ms in frame]
        delta = {k:max(whole)-max(t-r[k] for t,r in zip(whole,saved)) for k in CASES}
        out.append(dict(n=n,first_zone_end=boundaries(n)["zoned"][0],saved_ms=delta))
    goal = budget[key]["required_ms_per_selected_per_15_cycles"]
    avg = {k:mean(r["saved_ms"][k] for r in out) for k in CASES}
    return dict(owner=prior["owner"], target_ms=goal, samples=out, mean_ms=avg,
                enough_alone_in_model=avg["early_two"]>=goal,
                remaining_ms=goal-avg["early_two"])


def run(d):
    budget = wall65.read(d)
    return dict(tiers={key:screen(d,key,budget) for key in ("Q32","Q64")},
                formal=False, new_device_run=False, order_fixed=True,
                q64_clocks_before_s38=True, actual_readiness_measured=False,
                last_gdn_fully_hidden=True, extra_contention_cost_ms=0)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True, allow_nan=False))
