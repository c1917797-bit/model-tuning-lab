"""Cross-arm verification of the original Q32 depth-predicate discrepancies.

Invoke in the same environment as legacy350 32. No output IDs, prompts or
state values are exported. The two S62 checks must stand on their own first.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from legacy350 import bind, need, native32


def points(contexts, ranks):
    need(len(ranks) == 4, "rank count")
    result = []
    layouts = Counter()
    for step, item in enumerate(zip(contexts,*ranks,strict=True),1):
        (rows,layout,prior), *group = item
        for rank, record in enumerate(group):
            need(record.layout == layout, "step binding")
            for slot, (row,prev,depth) in enumerate(zip(rows,prior,record.depths,strict=True)):
                if not depth or (prev and prev[1] == depth):
                    continue
                need(prev is not None, "missing previous decode")
                key,start,q,_ = row
                result.append((step,rank,slot,key,start,q,prev[0],prev[1],depth))
                layouts[(step,slot,key)] += 1
    need(all(n==4 for n in layouts.values()), "different locations across ranks")
    return result


def compare(left,right):
    def describe(data):
        return dict(total=len(data), events=len({(p[0],p[2],p[3]) for p in data}),
                    requests=len({p[3] for p in data}),
                    starts=dict(Counter(str(p[4]) for p in data)),
                    sha256=hashlib.sha256(json.dumps(data,separators=(",",":")).encode()).hexdigest())
    return dict(native=describe(left),candidate=describe(right),same_locations=left==right,
                native_only=len(set(left)-set(right)),candidate_only=len(set(right)-set(left)),
                changes_original_result=False,formal=False)


def replay(ctx,root,arm):
    read = ctx.cache
    data = read.audit(root,arm)
    depth = ctx.transition(root,arm,data)
    frames,_,_ = read._sampler(root,arm)
    indices = points(read._contexts(frames),data["ranks"])
    need(depth["ok"] and depth["totals"]["unexplained"] == 0 and
         depth["totals"]["explained_resets"] == data["summary"]["totals_over_ranks"]["prior_mismatches"]
         == len(indices), "reset accounting")
    need(all(p[6]+1==p[0] and p[5]==2 and p[7:]==(2,1) for p in indices), "reset contract")
    return indices


if __name__ == "__main__":
    ctx = native32()
    root = Path(sys.argv[1])
    a = replay(ctx,ctx.root,ctx.old["sample"]["arm"])
    b = replay(ctx,root,bind(ctx,root))
    print(json.dumps(compare(a,b),sort_keys=True,allow_nan=False))
