"""Read-only S126 TP4 conditional budget. Usage: budget126.py ABS_STAGE AUDIT_SHA.

On the original evidence host only. Keep the two layers' windows separate.
Hold compute and measured dependency gaps fixed, then reselect a slow rank
after each intervention. The AR clocks include AddNorm. No isolated network
speed, model throughput, cross-rank causality or numerical result follows.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
import sys

import critical33 as c
import read126 as r


PINS = {"read126.py":"d708d0f8954f1634a31daecee380f0da67fa507433daade3166deb157771830f",
        "critical33.py":"665e78da3b50709f84ded90d0383737837047155955dce4f2b2685263744b035"}
LEVELS = (20,50,100)
SCENARIOS = tuple(f"joint_{i}" for i in LEVELS)+("erase_wait_intervals",)
TOL = 1e-7


def need(condition,reason):
    if not condition:
        raise ValueError("S126 budget "+reason)


def rank_path(events):
    """Rebuild a single rank's four transitions. All timestamps are local."""
    m = r.clock()(events)
    waits,exposed,slop = 0.,0.,0.
    for layer in range(2,6):
        for j in range(6):
            key = f"{layer}/wait.{j}"
            start,end = events[key+".start"],events[key+".end"]
            side = events[f"{layer}/ar{1+j//3}.{j%3}.end"]
            # The observer admits 2 us endpoint jitter per wait. Account for
            # actual excess, not the sum of all possible tolerance margins.
            elapsed = max(0.,end-start)
            blocking = max(0.,side-start)
            need(blocking<=elapsed+.002+TOL,"wait before communication end")
            waits += elapsed
            exposed += blocking
            slop += max(0.,blocking-elapsed)
    need(abs(waits-m["wait_sum"])<TOL and waits<m["whole"],"wait clock")
    def replay(pct):
        return c.restore_path(events,lambda *_:0.,comm_frac=pct/100.)
    need(abs(replay(0))<TOL,"zero intervention")
    deltas = [replay(x) for x in LEVELS]
    need(all(isfinite(d) and d>=-TOL for d in deltas) and
         all(x<=y+TOL for x,y in zip(deltas,deltas[1:])) and
         deltas[-1]<=exposed+TOL and exposed<=waits+slop+TOL, "critical-path bound")
    return dict(whole=m["whole"],wait=waits,exposed=exposed,slop=slop,
                gains=dict(zip(SCENARIOS,deltas+[waits])))


def rescore(paths):
    """Never use a different rank for the components of a single cycle."""
    need(len(paths)==4,"rank coverage")
    whole = [p["whole"] for p in paths]
    slow = max(range(4),key=whole.__getitem__)
    cases = {}
    for case in SCENARIOS:
        adjusted = [p["whole"]-p["gains"][case] for p in paths]
        critical = max(range(4),key=adjusted.__getitem__)
        gain = whole[slow]-adjusted[critical]
        need(min(adjusted)>0 and -TOL<=gain<=paths[slow]["gains"][case]+TOL,
             "invalid new critical rank")
        # If both ranks tie, the original one remains critical too.
        cases[case] = dict(saved_ms=gain,remaining_ms=adjusted[critical],
                           slow_physical=critical+2,
                           switched=adjusted[slow]+TOL<adjusted[critical])
    slop = max(p["slop"] for p in paths)
    tight = cases["joint_100"]["saved_ms"]
    loose = cases["erase_wait_intervals"]["saved_ms"]
    need(tight<=loose+slop+TOL and loose<=paths[slow]["wait"]+TOL,
         "rank-adjusted wait bound")
    return dict(whole_ms=whole[slow],slow_physical=slow+2,
                original_slow_wait_ms=paths[slow]["wait"],
                original_slow_dependency_wait_ms=paths[slow]["exposed"],
                max_rank_endpoint_excess_ms=slop,cases=cases)


def frame(group,anchor):
    # Revalidate window, timing closure, step, layout and original critical
    # rank for both arms. No frame timestamps or identifiers are exported.
    need(r.frame(group)==anchor,"reread mismatch")
    result = dict(step=anchor["step"],order=anchor["order"],partial_vtc=anchor["partial_vtc"])
    for index,arm in enumerate(anchor["order"]):
        clocks = [rec["cycles"][index]["ms"] for rec,_ in group]
        result[arm] = row = rescore([rank_path(e) for e in clocks])
        need(row["slow_physical"]==anchor[arm]["slow_physical"] and
             row["whole_ms"]==anchor[arm]["ms"]["whole"] and
             abs(row["original_slow_wait_ms"]-anchor[arm]["ms"]["wait_sum"])<TOL,
             "critical window mismatch")
        row["boundary"] = anchor[arm]["boundary"]
    return result


def summarize(rows):
    need(rows,"empty order")
    result = {}
    for arm in "AH":
        windows = [row[arm] for row in rows]
        cases = {}
        for name in SCENARIOS:
            data = [x["cases"][name] for x in windows]
            saved = [x["saved_ms"] for x in data]
            cases[name] = dict(mean_saved_ms=mean(saved),median_saved_ms=median(saved),
                               min_saved_ms=min(saved),max_saved_ms=max(saved),
                               critical_switches=sum(x["switched"] for x in data))
        result[arm] = dict(samples=len(windows),mean_whole_ms=mean(x["whole_ms"] for x in windows),
                           mean_original_slow_wait_ms=mean(x["original_slow_wait_ms"] for x in windows),
                           mean_original_slow_dependency_wait_ms=mean(
                               x["original_slow_dependency_wait_ms"] for x in windows),
                           max_endpoint_excess_ms=max(x["max_rank_endpoint_excess_ms"] for x in windows),
                           cases=cases)
    return result


def review(stage,digest):
    for module in (r,c):
        path = Path(module.__file__)
        need(sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==PINS[path.name],
             "reader revision")
    anchor = r.review(stage,digest)
    doc = json.loads(r.read(stage/"audit.json",digest),object_pairs_hook=r.unique)
    root = stage.parent.parent/doc["owner"]/"Bobs"
    ranks = [r.source(root,i,doc["cycle126"][i],doc["hhk123"]["ranks"][i]) for i in range(4)]
    need(all(len(rank)==len(anchor["frames"])==16 for rank in ranks),"step coverage")
    rows = [frame(group,prior) for group,prior in zip(zip(*ranks),anchor["frames"])]
    summary = summarize(rows)
    by_order = {order:summarize([x for x in rows if x["order"]==order]) for order in ("AH","HA")}
    need(all(g[arm]["samples"]==8 for g in by_order.values() for arm in "AH"), "order coverage")
    return dict(audit_sha256=digest,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                reader_sha256=PINS,cycle35_sha256=anchor["cycle35_sha256"],
                A=anchor["A"],H=anchor["H"],frames=rows,summary=summary,by_order=by_order,
                partial_vtc=anchor["partial_vtc"],scope="Q32, S126 diagnostic, different layer windows",
                assumptions=["joint_20/50/100 shorten all SUM plus AddNorm intervals by that percent.",
                    "Keep rank-local compute, launches, producer dependencies and measured gaps.",
                    "erase_wait_intervals removes even event overhead, without propagating new stalls.",
                    "Scenarios overlap. No inter-rank feedback or new contention is modeled."],
                formal=False,numerical_gate_passed=False,same_layer_pairs=False,new_inference=False,
                timing_authorized=False,throughput_claim=False,causal=False,conditional_only=True)


if __name__=="__main__":
    need(len(sys.argv)==3,"ABS_STAGE AUDIT_SHA")
    print(json.dumps(review(Path(sys.argv[1]),sys.argv[2]),sort_keys=True,allow_nan=False))
