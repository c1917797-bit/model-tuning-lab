"""Test one prefix-based alternative to greedy FIFO for a fully visible short queue.

The choice sees no profile, score, ordinal, recorded geometry, or answer.
It requires a strict split of the prefix trie into two contiguous families.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from capacity223 import FINAL, STAGES
from context329 import full_reuse
from intake220 import batch_rows
from join313 import native
from proof310 import need, read
from q64_audit import digest


def lcp(a,b):
    return next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def choose(prompts,budget=8064):
    # First request is already in flight; at most two decode rows per live request.
    need(1<=len(prompts)<=32 and all(prompts), "empty prompt or invalid concurrency")
    if len(prompts)<5 or any(len(p)>=896 for p in prompts):
        return "outside",None
    sizes=list(map(len,prompts[1:]))
    if sum(sizes)+2<=budget:
        return "fits",None
    depths=[lcp(x,y) for x,y in zip(prompts[1:],prompts[2:])]
    low=min(depths)
    if depths.count(low)!=1:
        return "no_unique_boundary",None
    split=depths.index(low)+1
    if min(split,len(sizes)-split)<2:
        return "singleton",None
    if sum(sizes[:split])+2>budget or sum(sizes[split:])+2*(split+1)>budget:
        return "no_fit",None
    return "two_prefix_groups",split


def evaluate(l,review):
    reports={}
    for k,ref in read(review,FINAL)["profiles"].items():
        counters=Counter()
        pressure=Counter()
        targets=[]
        need(ref["indices"]==list(STAGES),"stages")
        for stage in STAGES:
            root,rows=native(l,ref,k,stage)
            for first,pin,steps,gap,records in batch_rows(root,stage,rows):
                file=root/f"batch-{first:05d}"/"REQUEST.json"
                need(digest(file)==pin,"source")
                prompts=read(file)["prompt"]
                reason,cut=choose(prompts)
                counters[reason]+=1
                layout=full_reuse(list(map(len,prompts)),steps,gap)
                relevant=layout and len(layout)>1 and layout[1][0]==1
                if relevant and not gap and all(len(p)<896 for p in prompts):
                    n=steps[1][0]
                    if n+1<len(prompts):
                        can_fit=sum(map(len,prompts[1:n+2])) + steps[1][3]<=8064
                        if can_fit:
                            pressure["cases"]+=1
                            pressure["boundary_exact"]+=int(cut==n)
                    if cut is not None:
                        pressure["eligible"]+=1
                        pressure["same_as_native"]+=int(cut==n)
                if any(row["ordinal"] in ref["frozen"]["lost"] for row in records):
                    targets.append(dict(first=first,reason=reason,proposed=cut,
                                        observed=steps[1][0] if relevant else None))
        need(sum(counters.values())==439,"all packets")
        reports[k]=dict(packets=counters,subset=pressure,loss_packets=targets)
    return dict(profiles=reports,formal=False,lossless=False,npu_candidate=False)


if __name__=="__main__":
    print(json.dumps(evaluate(*map(Path,sys.argv[1:])),sort_keys=True))
