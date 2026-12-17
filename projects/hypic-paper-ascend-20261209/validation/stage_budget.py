"""Read the step wall-clock budgets of the *unprofiled* 32-request arms.

Do not infer latency savings from an operator sum. Start with the prefill
that first consumes a full 8064-token chunk of the measured burst, verify
stream overlap and check its end against the raw measured wall.
"""
import json
from pathlib import Path
import re
import statistics
import sys
import audit_hypic_34 as gate


def estimate(root):
    d=gate.locate(root)
    rows=[gate.read(d/"client"/key/"receipt.json") for key in gate.KEYS[2:]]
    wall=(max(r["done_ns"] for r in rows)-min(r["submit_ns"] for r in rows))/1e9
    gate.require(len(rows)==32 and all(len(r["output_token_ids"])==512 for r in rows)
                 and max(r["submit_ns"] for r in rows)<min(r["done_ns"] for r in rows), "32-way burst")
    text=(d/"server.stdout").read_text()
    matches=re.findall(r'Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, (\d+) generation requests, (\d+) generation tokens, iteration elapsed time: ([0-9.]+) ms',text)
    frames=[(int(i),int(n),int(t),int(b),int(q),float(s)/1000) for i,n,t,b,q,s in matches]
    gate.require([f[0] for f in frames]==list(range(frames[0][0],frames[-1][0]+1)),"missing server step")
    start=max(j for j,(_,_,t,b,_,_) in enumerate(frames) if b==0 and t>4000)
    while start>0 and frames[start-1][3]==0:
        start-=1
    window=frames[start:]
    gate.require(window[0][2]==8064 and all(t or b for _,_,t,b,q,s in window),"boundary")
    groups={}
    for i,n,t,b,q,s in window:
        section="context" if t else ("K1_full" if b==32 and q==64 else "other_decode")
        groups.setdefault(section,[]).append(s)
    geometry=gate.read(d/"client"/"NATIVE_ITERATION_GEOMETRY.json")
    gate.require(len(groups["K1_full"])==geometry["pure_stock_MTP1_BS32_64_ticks"], "measured width")
    recorded=sum(s for *_,s in window)
    gate.require(.93<recorded/wall<=1.01, "timing boundary")
    stages={}
    for name,costs in groups.items():
        seconds=sum(costs)
        stages[name]=dict(steps=len(costs),seconds=seconds,median_ms=statistics.median(costs)*1000,
                          fraction_of_wall=seconds/wall,
                          per_step_ms_to_15pct=wall*1000*(.15/1.15)/len(costs),
                          max_gain_pct_if_free=100*seconds/(wall-seconds))
    return dict(run=d.parent.name, first=window[0][0],last=window[-1][0],
                wall_s=wall, unassigned_s=wall-recorded, stages=stages)


if __name__=="__main__":
    print(json.dumps([estimate(Path(p)) for p in sys.argv[1:]],indent=2))
