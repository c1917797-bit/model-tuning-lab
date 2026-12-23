"""Reopen S126 on the evidence host. Usage: read126.py ABS_STAGE AUDIT_SHA.

The two layouts run in different four-layer windows of a single forward.
Use one slow rank per entire window. No same-layer, causal, formal timing
or accuracy claim. Only aggregate device durations in ms leave this reader.
"""
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median
import sys

import cycle35


STEPS = tuple(range(532,579,3))
ORDERS = ("AH","HA","HA","AH")
OFFSETS = (0,8)
CALLS = {0: (4,5,6), 8: (10,11,12)}
PARTITION = ("o","mlp","q","merge_norm","merge_q","wait_sum","projection_other",
             "attention","ba","gdn","consumer_other")
SUBTOTALS = ("projection","consumer_interval")
NESTED = ("ar_norm_sum","compute_ar_norm_intersection","gate_ar_norm_intersection",
          "fia","fla","vtc")
KEYS = ("whole",)+PARTITION+SUBTOTALS+NESTED
HASH = re.compile("[0-9a-f]{64}")
READER = "667b99be6d2ff5e56d5d83f097e35c4b9eeaf2bf0ab3b472f731497c9555681b"


def need(ok,reason):
    if not ok:
        raise ValueError("S126 "+reason)


def pin(x):
    return type(x) is str and HASH.fullmatch(x) is not None


def unique(pairs):
    doc = dict(pairs)
    need(len(doc)==len(pairs),"duplicate JSON field")
    return doc


def read(path,digest):
    need(pin(digest) and path.is_file() and path.resolve(strict=True)==path,"file "+path.name)
    raw = path.read_bytes()
    need(sha256(raw).hexdigest()==digest,"digest "+path.name)
    return raw


def lines(path,digest):
    raw = read(path,digest)
    need(raw.endswith(b"\n"),"truncated "+path.name)
    return [json.loads(row,object_pairs_hook=unique) for row in raw.splitlines()]


@lru_cache(maxsize=1)
def clock():
    # S35 verifies S32, its observer and dependencies. Its only changes to
    # the S32 summarizer are handling missing (not half-present) VTC events.
    code = Path(cycle35.__file__).read_bytes().replace(b"\r\n",b"\n")
    need(sha256(code).hexdigest()==READER,"cycle35 reader")
    return cycle35.readers()[1]


def source(root,rank,digest,meta):
    worker = meta["pid"]
    need(meta["rank"]==rank and type(worker) is int and worker>0,"worker")
    logs = lines(root/f"hhk123-r{rank}.jsonl",meta["sha256"])
    index = {x["step"]:x for x in logs}
    need(len(logs)==len(index)==meta["steps"] and list(index)==sorted(index),
         "HHK inventory")
    cycles = lines(root/f"cycle126-r{rank}.jsonl",digest)
    need(tuple(x["step"] for x in cycles)==STEPS,"step coverage")
    result = []
    for i,rec in enumerate(cycles):
        order = ORDERS[i%4]
        step = rec["step"]
        need(step in index and type(step) is int and rec["rank"]==rank and
             rec["physical"]==rank+2 and rec["pid"]==worker and rec["order"]==order
             and pin(rec["layout"]), "cycle identity or order")
        hit = index[step]
        need(hit["rank"]==rank and hit["pid"]==worker and hit["layout"]==rec["layout"]
             and hit["completed"] is True and hit["count"]==48 and hit["taken"]==45
             and hit["checked"]==0 and hit["checks"]==[] and hit["fallback"]=={"control":3},
             "control, fallback or first-use check in sample")
        uses = []
        for use in hit["uses"]:
            first,count = use["first"],use["count"]
            need(type(first) is int and type(count) is int and 1<=first<=48 and
                 0<count<=49-first,"call range")
            uses.extend(range(first,first+count))
        control = CALLS[OFFSETS[order.index("A")]]
        need(uses==[j for j in range(1,49) if j not in control],"adapter call coverage")
        widths = hit["widths"]
        need(2<=len(widths)<=32 and all(type(w) is int and w>=2 for w in widths)
             and min(widths)==2 and max(widths)>256,"mixed batch")
        n = sum(widths)
        need(7168<=n<=8064 and n%2==0 and len(rec["cycles"])==2,"geometry")
        for window,offset,arm in zip(rec["cycles"],OFFSETS,order):
            need(window["offset"]==offset and window["arm"]==arm and window["n"]==n,
                 "cycle label or row count")
        result.append((rec,widths))
    return result


def window(rows,offset):
    need(len(rows)==4 and offset in OFFSETS,"TP4 window")
    metrics = []
    marks = []
    for row in rows:
        m = clock()(row)
        marked = [offset+i+1 for i in (3,4,5) if f"{i}/vtc.start" in row]
        need(m["vtc_marked_layers"]==len(marked) and ("vtc" in m)==(len(marked)==3),
             "VTC marks")
        need(all(isfinite(m[k]) for k in KEYS if k!="vtc" or k in m) and
             abs(sum(m[k] for k in PARTITION)-m["whole"])<.005 and
             abs(sum(m[k] for k in SUBTOTALS)-m["whole"])<.005 and
             0<m["fia"]<=m["attention"]+.002 and 0<m["fla"]<=m["gdn"]+.006,
             "cycle partition")
        metrics.append(m)
        marks.append(marked)
    whole = [m["whole"] for m in metrics]
    r = max(range(4),key=whole.__getitem__)
    partial = any(len(a)!=3 for a in marks)
    # Do not invent a zero duration on any incomplete VTC path. Retain the
    # marked-layer inventory even when the missing event is off critical rank.
    values = {k:metrics[r].get(k) for k in KEYS}
    return dict(boundary=[2+offset,6+offset],slow_rank=r,slow_physical=r+2,
                rank_whole_ms=whole,ms=values,partial_vtc=partial,
                vtc_layers_by_rank=marks)


def frame(group):
    need(len(group)==4,"rank coverage")
    one,widths = group[0]
    order = one["order"]
    need(all(row["step"]==one["step"] and row["order"]==order and
             row["layout"]==one["layout"] and w==widths for row,w in group),
         "layout drift across ranks")
    sides = {arm:window([row["cycles"][j]["ms"] for row,_ in group],OFFSETS[j])
             for j,arm in enumerate(order)}
    a,h = (sides[arm]["ms"] for arm in "AH")
    delta = {k:a[k]-h[k] if a[k] is not None and h[k] is not None else None for k in KEYS}
    need(abs(sum(delta[k] for k in PARTITION)-delta["whole"])<.01,"delta closure")
    return dict(step=one["step"],n=sum(widths),order=order,
                partial_vtc=any(x["partial_vtc"] for x in sides.values()),
                A_minus_H_ms=delta,**sides)


def summarize(rows):
    need(rows,"empty sample")
    def field(key):
        pairs = [(r["A"]["ms"][key],r["H"]["ms"][key],r["A_minus_H_ms"][key])
                 for r in rows if r["A_minus_H_ms"][key] is not None]
        if not pairs:
            return dict(observed=0,mean_A_ms=None,mean_H_ms=None,
                        mean_delta_ms=None,median_delta_ms=None,H_faster=None)
        a,h,d = zip(*pairs)
        return dict(observed=len(pairs),mean_A_ms=mean(a),mean_H_ms=mean(h),
                    mean_delta_ms=mean(d),median_delta_ms=median(d),
                    H_faster=sum(x>0 for x in d))
    return dict(samples=len(rows),partial_vtc=sum(r["partial_vtc"] for r in rows),
                fields={key:field(key) for key in KEYS})


def review(stage,digest):
    need(stage.is_absolute() and stage.is_dir() and stage.resolve(strict=True)==stage,
         "absolute stage")
    doc = json.loads(read(stage/"audit.json",digest),object_pairs_hook=unique)
    owner = doc["owner"]
    need(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*",owner) and doc.get("formal",False) is False,
         "owner or formal flag")
    root = stage.parent.parent/owner/"Bobs"
    need(root.is_dir() and root.resolve(strict=True)==root,"owner path")
    hashes = doc["cycle126"]
    workers = doc["hhk123"]["ranks"]
    need(len(hashes)==len(workers)==4 and len(set(hashes))==4 and
         len(set(x["pid"] for x in workers))==4,"worker inventory")
    groups = [source(root,r,hashes[r],workers[r]) for r in range(4)]
    rows = [frame(group) for group in zip(*groups)]
    need(len(rows)==16 and [x["order"] for x in rows]==list(ORDERS)*4,"order inventory")
    by_order = {order:summarize([r for r in rows if r["order"]==order]) for order in ("AH","HA")}
    blocks = []
    for j in range(0,len(rows),4):
        chunk = rows[j:j+4]
        blocks.append(dict(steps=[r["step"] for r in chunk],
                           mean_A_minus_H_ms={k:mean(r["A_minus_H_ms"][k] for r in chunk)
                                              for k in ("whole","projection","attention","gdn","fla")}))
    return dict(owner=owner,audit_sha256=digest,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                cycle35_sha256=READER,frames=rows,summary=summarize(rows),by_order=by_order,blocks=blocks,
                partition=PARTITION,subtotals=SUBTOTALS,nested_or_overlapping=NESTED,
                partial_vtc=any(r["partial_vtc"] for r in rows),
                A="S38 stock FLA adapter inside candidate",H="S123 HHK",
                scope="Q32 device clocks, same forward, different layer windows. Positive A-H means H shorter.",
                same_layer_pairs=False,causal=False,formal=False,numerical_gate_passed=False,
                throughput_claim=False,timing_authorized=False)


if __name__=="__main__":
    need(len(sys.argv)==3,"ABS_STAGE AUDIT_SHA")
    print(json.dumps(review(Path(sys.argv[1]),sys.argv[2]),sort_keys=True,allow_nan=False))
