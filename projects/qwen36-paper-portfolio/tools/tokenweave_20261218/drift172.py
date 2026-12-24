"""Audit batch admission and first divergent token positions without returning token IDs.

Use one interpreter per profile. No aggregate iteration record identifies a request.
The packet is the unit of comparison. Never assign kernel effects to a single row.
"""
from itertools import zip_longest
import json
from pathlib import Path
import sys

from read170 import audit, require, digest, manifest, JOB
from risk138 import PAT


def difference(left, right):
    return next((i for i, (x, y) in enumerate(zip_longest(left, right), 1) if x != y), None)


def split(log, packets):
    rows = [tuple(map(int, x)) for x in PAT.findall(log)]
    require(len(rows) == log.count("Iteration(") and rows, "incomplete iterations")
    parts = []
    for expected, (i, p, c, d, g) in enumerate(rows):
        require(i == expected and bool(p) == bool(c) and 1 <= p+d <= 32 and d <= g <= 2*d,
                "iteration geometry")
        if p and not d:
            parts.append([])
        require(parts, "no packet start")
        parts[-1].append((p, c, d, g))
    require(len(parts) == packets+1 and len(parts[-1]) == 1 and parts[-1][0][0] == 1,
            "ambiguous packet boundary or missing barrier")
    return parts[:-1]


def geometry(steps, prompts, cached):
    pre = [s for s in steps if s[0]]
    total = sum(map(len, prompts))
    require(cached == 0 and sum(x[1] for x in pre) == total, "cached or preempted prompt")
    require(sum(x[0] for x in pre) == len(prompts) and steps[:len(pre)] == pre,
            "split prompt or interleaved chunk")
    # Compatibility with an ordered partition, not a proof of row identity.
    end = 0
    compatible = True
    for p, c, d, _ in pre:
        compatible &= d == end and c == sum(map(len, prompts[end:end+p]))
        end += p
    return dict(prefill=pre, order_compatible=compatible, steps=len(steps))


def trace(root, n, plugin):
    folders = sorted(root.glob("batch-*"))
    require(len(folders) == n, "packet count")
    parts = split((root/"server.stdout").read_text(errors="replace"), n)
    result = []
    mixed = []
    for path, steps in zip(folders, parts, strict=True):
        req = json.loads((path/"REQUEST.json").read_bytes())
        res = json.loads((path/"RESPONSE.json").read_bytes())
        prompts = req["prompt"]
        cached = res["usage"]["prompt_tokens_details"]["cached_tokens"]
        profile = geometry(steps, prompts, cached)
        profile.update(mixed_direct_calls=0, projection_eligible=[],
                       first=int(path.name.split("-")[-1]), size=len(prompts))
        for p,c,d,g in profile["prefill"]:
            if p and d:
                mixed.append((profile, p+d, c+g))
                # Necessary token-count condition from tw_live.forward only.
                if 7168 <= c+g <= 8064 and (c+g) % 2 == 0:
                    profile["projection_eligible"].append(c+g)
        result.append((profile, [x["token_ids"] for x in res["choices"]], steps,
                       digest(path/"REQUEST.json")))
    if plugin:
        for rank in range(4):
            path = root/"q38_weave"/"vtc22"/f"vtc22-{rank}.jsonl"
            events = list(map(json.loads, path.read_bytes().splitlines()))[2:]
            for (p,n,rows), e in zip(mixed, events, strict=True):
                require(e["event"] == "mixed" and e["rank"] == rank and not e["failed"]
                        and e["requests"] == n and e["scheduled"] == rows, "unmapped activation")
                p["mixed_direct_calls"] += len(e["hits"])
    return result


def compare(first, a, b):
    x, u, sa, ha = a
    y, v, sb, hb = b
    require(ha == hb and x["first"] == y["first"] == first and
            len(u) == len(v) == x["size"] == y["size"], "packet identity")
    diffs = [(first+i, pos) for i,(l,r) in enumerate(zip(u,v,strict=True))
             if (pos := difference(l,r)) is not None]
    return dict(A=x, B=y, same_prefill=x["prefill"] == y["prefill"],
                first_step_difference=difference(sa,sb), differences=diffs)


def profile(base,k,index):
    # The full replay validates raw HTTP responses, plans, services and scoring.
    proof = audit(base,k,index)
    folder = base/str(k)/f"part-{index:03d}"
    owners = [x["owner"] for x in proof["clock"]]
    require(manifest(folder,owners) == proof["receipt"], "receipt")
    paths = [base.parent/name/role for name,role in zip(owners,("native","candidate"),strict=True)]
    count = (proof["count"]+31)//32
    a,b = [trace(root,count,i==1) for i,root in enumerate(paths)]
    cursor = 1483+(index-13)*128
    waves = []
    for x,y in zip(a,b,strict=True):
        waves.append(compare(cursor,x,y))
        cursor += len(x[1])
    require(cursor == 1483+(index-13)*128+proof["count"] and
            [j for w in waves for j,_ in w["differences"]] == proof["different_ids"] and
            sum(w["B"]["mixed_direct_calls"] for w in waves) == proof["direct"], "wave replay")
    return dict(proof=proof,waves=waves)


def combine(base,index,h32,h64):
    left,right = [json.loads(p.read_bytes()) for p in (h32,h64)]
    require(base.name == JOB and base.resolve(strict=True) == base, "job")
    groups = []
    for k,obj in zip((32,64),(left,right)):
        proof = obj["proof"]
        folder = base/str(k)/f"part-{index:03d}"
        owners = [x["owner"] for x in proof["clock"]]
        require(proof["profile"] == k and proof["index"] == index and
                manifest(folder,owners) == proof["receipt"], "wrong proof")
        data = [trace(base.parent/name/role,len(obj["waves"]),i==1)
                for i,(name,role) in enumerate(zip(owners,("native","candidate"),strict=True))]
        require(json.loads(json.dumps([compare(a[0]["first"],a,b)
                for a,b in zip(*data,strict=True)])) == obj["waves"], "wave drift")
        groups.extend(data)
    report = []
    for items in zip(*groups,strict=True):
        require(len({x[-1] for x in items}) == 1, "different prompt packets")
        a,b,c,d = [entry[1] for entry in items]
        same = lambda x,y: sum(m == n for m,n in zip(x,y,strict=True))
        first = items[0][0]["first"]
        positions = [dict(ordinal=first+j,position=pos,
                          same_as_native32=[m[pos-1:pos]==z[pos-1:pos] for m in (u,v)],
                          common_prefix_with_native32=[m[:pos-1]==z[:pos-1] for m in (u,v)])
                     for j,(z,u,v) in enumerate(zip(a,c,d,strict=True))
                     if (pos := difference(u,v)) is not None and pos <= min(len(z),len(u),len(v))]
        report.append(dict(first=first,n=len(a),profiles=["32A","32B","64A","64B"],
                           exact_vs_native32=[same(a,r) for r in (a,b,c,d)],
                           exact64=same(c,d),first64=positions))
    return dict(index=index,paired=report,formal=False,lossless=False)


if __name__ == "__main__":
    base=Path(sys.argv[1])
    index=int(sys.argv[2])
    if len(sys.argv)==4:
        result=profile(base,int(sys.argv[3]),index)
    else:
        result=combine(base,index,*map(Path,sys.argv[3:]))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
