"""Test one FCFS aligned-prefill hypothesis against sealed MMLU packets.

Predict all steps from lengths and the initial number admitted. No model outputs
or later engine counts enter prediction. Aggregate logs cannot identify a worker
row. Keep APC gaps, early retirement and other incompatible packets separate.
"""
from pathlib import Path
import json
import sys
import four184 as four
import wave183 as wave
from q64_audit import check, digest, read
from drift172 import difference


def predict(lengths, initial):
    check(1 <= initial <= len(lengths) <= 32 and
          all(type(n) is int and 0 < n < 1792 for n in lengths), "length range")
    cursor = 0
    tails = {}
    finished = {}
    history = []
    while len(finished) < len(lengths):
        done = len(finished)
        budget = 8064 - 2*done
        active, tails = tails, {}
        budget -= sum(active.values())
        check(budget >= 0, "tail capacity")
        limit = len(lengths) if history else initial
        while cursor < limit:
            n = lengths[cursor]
            chunk = min(n, 896)
            if chunk > budget:
                break
            active[cursor] = chunk
            if n > chunk:
                tails[cursor] = n - chunk
            budget -= chunk
            cursor += 1
        check(active and (history or cursor == initial), "first wave")
        shape = [len(active), sum(active.values()), done, 2*done]
        history.append(shape)
        for pos in active:
            if pos not in tails:
                finished[pos] = len(history)
    check(sum(v[1] for v in history) == sum(lengths), "context coverage")
    return history, [finished[i] for i in range(len(lengths))]


def bounds(step, token):
    # First output at prefill completion, then one or two tokens per MTP1 step.
    check(step >= 1 and token >= 1, "token range")
    return [step+token//2, step+token-1]


def volumes(prompts, seen, gap):
    """Deduct only a unique set of previous full-block candidates, never a cache claim."""
    check(gap >= 0 and gap % 896 == 0, "block multiple")
    lengths = list(map(len,prompts))
    candidates = [i for i,p in enumerate(prompts) if len(p)>896 and tuple(p[:896]) in seen]
    seen.update(tuple(p[:896]) for p in prompts if len(p)>896)
    if gap:
        if len(candidates)*896 != gap:
            return None
        for i in candidates:
            lengths[i] -= 896
    return lengths


def examine(owner, group, seen):
    folder = owner/("batch-%05d" % group["first"])
    check(digest(folder/"REQUEST.json")==group["request"], "request")
    prompts = read(folder/"REQUEST.json")["prompt"]
    check(len(prompts)==group["n"], "members")
    lengths = volumes(prompts, seen, group["gap"])
    if max(map(len,prompts)) >= 1792:
        return "range", None
    if lengths is None:
        return "ambiguous", None
    rows = [list(v) for v in group["prefill"]]
    try:
        pred, ends = predict(lengths, rows[0][0])
    except ValueError:
        return "incompatible", None
    if pred != rows:
        return "different", None
    return ("conditional" if group["gap"] else "consistent"), ends


def profile(job, folder, index, label):
    from collections import Counter
    check(label in four.LABELS, "arm")
    item = wave.load(job,folder,int(label[:2]),label[2],index)
    owner = job.parent/item["score"]["owner"]/("native" if label[2]=="A" else "candidate")
    groups = {}
    seen = set()
    statuses = Counter()
    for g in item["groups"]:
        status, end = examine(owner,g,seen)
        statuses[status] += 1
        groups[g["first"]] = (g, end, owner)
    return item["audit"], dict(statuses), groups


def audit(job, folder, index, x, y):
    report = four.audit(job,folder,index,x,y)
    arms = {}
    counts = {}
    for label in four.LABELS:
        pin,counts[label],arms[label] = profile(job,folder,index,label)
        check(pin==report["sources"][label], "source")
    result = []
    for first in report["pairs"]["64A-64B"]["different_batches"]:
        a,b = [arms[label][first] for label in ("64A","64B")]
        if a[1] is None or b[1] is None:
            result.append(dict(first=first,compatible=False))
            continue
        def responses(arm):
            g,_,root = arm
            path = root/("batch-%05d"%first)
            check(digest(path/"RESPONSE.json")==read(path/"HTTP.json")["response"],"response")
            choices = read(path/"RESPONSE.json")["choices"]
            check([x["index"] for x in choices]==list(range(g["n"])), "order")
            return [x["token_ids"] for x in choices]
        positions = [difference(u,v) for u,v in zip(responses(a),responses(b),strict=True)]
        ends = list(zip(a[1],b[1],strict=True))
        moved = [first+i for i,(l,r) in enumerate(ends) if l!=r]
        affected = {z["ordinal"]:z for z in report["changes"] if z["first_change_64"] is not None}
        details = []
        for i,pos in enumerate(positions):
            if first+i not in affected:
                continue
            check(pos==affected[first+i]["first_change_64"], "position")
            frames = [arm[0]["prefill"][step-1] for arm,step in zip((a,b),ends[i],strict=True)]
            details.append(dict(ordinal=first+i,first_change=pos,end=ends[i],
                                prefill_rows=[c+g for n,c,d,g in frames],
                                possible_emission_steps=[bounds(step,pos) for step in ends[i]]))
        result.append(dict(first=first,compatible=True,moved=moved,
                           changed=sum(pos is not None for pos in positions),
                           changed_same_step=sum(pos is not None and l==r for pos,(l,r) in
                                                 zip(positions,ends,strict=True)),
                           initial=[t[0]["prefill"][0][0] for t in (a,b)],
                           direct=[t[0]["direct"] for t in (a,b)], changes=details))
    check(sum(z.get("changed",0) for z in result)<=report["pairs"]["64A-64B"]["changed"],"count")
    return dict(method="FCFS-896-MTP1",sources=report["sources"],packets=counts,
                free_changed=report["pairs"]["64A-64B"]["changed"],differences=result,
                worker_order_observed=False,formal=False,lossless=False)


if __name__=="__main__":
    job,folder,index,x,y = sys.argv[1:]
    print(json.dumps(audit(Path(job),Path(folder),int(index),x,y),sort_keys=True))
