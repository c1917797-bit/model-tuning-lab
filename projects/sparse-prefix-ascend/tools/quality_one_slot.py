"""One-snapshot online tail-offset ablation on a different group of QuALITY articles.

Use the train file as a second workload only, never inspect answers. Recompute
every ten arrivals using past retained overlaps. Each policy has one full slot.
"""
from collections import Counter
import json
from pathlib import Path
import random
import sys

from quality_online import load


def select(hist, end):
    """One-point DP. A gap of d blocks restores end-d if the observed loss is <= d."""
    if not hist:
        return 1
    mass=0.0
    best=(-1.0,0)
    for gap in sorted(hist):
        mass+=hist[gap]
        if gap<=end-8:
            best=max(best,((end-gap)*mass,-gap))
    return -best[1]


def estimate(cases):
    prev=()
    planned={}
    histogram,cache=Counter(),{}
    earned=Counter()
    slots=Counter()
    matches=Counter()
    for i,(ids,doc) in enumerate(cases):
        if i%10==0:
            cache=dict(histogram)
        n=min(128,(len(ids)-2)//128)
        depth=0
        if prev and prev[:1024]==ids[:1024]:
            depth=min(len(prev),len(ids)-2)//128
            while depth>=8 and prev[:128*depth]!=ids[:128*depth]:
                depth-=1
        if depth>=8:
            earned["all_blocks"]+=128*depth
            matches["all_blocks"]+=1
            for name,position in planned.items():
                if position<=depth:
                    earned[name]+=position*128
                    matches[name]+=1
        for distance in histogram:
            histogram[distance]*=0.99
        if depth>=8:
            histogram[len(prev)//128-depth]+=1.0
        planned=dict(tail=n,back1=max(8,n-1),back2=max(8,n-2),
                     learned=n-select(cache,n),document=max(8,min(n,doc//128)))
        slots.update({k:v*128 for k,v in planned.items()})
        prev=ids[:128*n]
    return dict(n=len(cases),total=sum(len(ids) for ids,_ in cases),
                reused=earned,requests=matches,kv_tokens_at_insert=slots)


if __name__=="__main__":
    seq=list(load(*map(Path,sys.argv[1:]),split="train"))
    if len(seq)!=2523:
        raise ValueError("unexpected training set size")
    shuffled=seq.copy()
    random.Random(20261218).shuffle(shuffled)
    print(json.dumps(dict(source=estimate(seq),shuffled=estimate(shuffled)),sort_keys=True))
