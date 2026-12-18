"""Cross-check two sparse plans, keeping numerical and opportunity decisions separate."""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

from sparse_trial import audit, build, lines, read, require


def ceiling(depths, limit=None):
    """Hindsight-only exhaustive ceiling. Never select the next plan on these labels."""
    choices = ((sum(max((v for v in pair if v<=d),default=0) for d in depths), pair)
               for pair in combinations(range(1024,16385,128),2) if limit is None or sum(pair)<=limit)
    n, pair = max(choices)
    return dict(reused=n,positions=pair)


def different(x,y):
    return x["ids"]!=y["ids"] or x["finish"]!=y["finish"]


def check(a,b,wheel):
    cfg,requests = build(Path(__file__).resolve().parent,"qwen38-27b")
    result = audit(a,b,wheel,cfg,requests)
    ranks = result["ranks"]
    require(len({x["pid"] for x in ranks})==4 and
            all(r["bytes_per_epoch"]==ranks[0]["bytes_per_epoch"] and r["publications"]==6
                and r["hits"]==28 and r["readback_epochs"]==[1,2,5,6] for r in ranks), "rank coverage")
    root = b/"prefix"
    scheduled = lines(root/"scheduler.jsonl")
    last = {e["slot"]:e["epoch"] for e in scheduled if e["mode"]=="cold"}
    require(set(last)=={0,1} and set(last.values())=={5,6}, "expected final DP slots")
    for i in range(4):
        require(not any((root/"tickets"/str(i)).iterdir()),"unconsumed ticket")
        for slot,epoch in last.items():
            f = root/f"slot-{slot}-rank-{i}.ready"
            require(not f.is_symlink() and f.read_text().strip()==str(epoch),"stale slot")
    A,B = (lines(p/"probe/details.jsonl") for p in (a,b))
    require(len(A)==len(B)==34 and not {x["response_id"] for x in A}&{x["response_id"] for x in B},
            "responses overlap")
    counts,policy = {},{}
    for group,plan in cfg["plans"].items():
        rows = [r for r in B if r["group"]==group]
        histogram = Counter(r["prefix_tokens"] for r in rows)
        require(set(histogram)==set(plan) and len(rows)==11 and
                sum(k*v for k,v in histogram.items())==cfg["coverage"][group], "unexercised checkpoint")
        counts[group] = histogram
        trials = [r for r in B if r["group"]==group+"_repeat"]
        stable = all(not different(r,rows[0]) for r in trials)
        policy[group]=dict(repeat_stable=stable,normal_stops=sum(r["finish"]=="stop" for r in rows))
    def splits(rows):
        return [[r for r in rows if r["group"]==name] for name in ("fixed","dp")]
    agreement = {}
    for key,rows in [("A",A),("B",B)]:
        fixed,dp = splits(rows)
        require([r["request_sha256"] for r in fixed]==[r["request_sha256"] for r in dp],"different questions")
        agreement[key]=sum(not different(x,y) for x,y in zip(fixed,dp,strict=True))
    mismatch = [x["index"] for x,y in zip(A,B,strict=True) if different(x,y)]
    measured_bad = [i for i in mismatch if B[i]["group"] not in ("build","evict")]
    covered=cfg["coverage"]
    return dict(exact_all=len(A)-len(mismatch),mismatch=mismatch,hot_mismatch=measured_bad,
                checkpoint_use=counts,details=policy,within_arm=agreement,
                numeric_probe_ok=not mismatch and all(v["repeat_stable"] for v in policy.values())
                    and all(v==11 for v in agreement.values()),
                improves_coverage=covered["dp"]>covered["fixed"],
                gain_reused=covered["dp"]-covered["fixed"],
                hindsight_same_slots=ceiling(cfg["test"]),
                hindsight_same_slots_and_kv=ceiling(cfg["test"],sum(cfg["plans"]["fixed"])),
                results=result["results"],payload_bytes_per_rank=ranks[0]["bytes_per_epoch"])


if __name__=="__main__":
    print(json.dumps(check(*map(Path,sys.argv[1:])),allow_nan=False))
