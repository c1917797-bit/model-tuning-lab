"""S133. Offline S130 split localization, no inferred physical worker slots.

python3 -B slot133.py "$D" on the original evidence host. The simultaneous
arms have no worker trace. Keep the feasible outer bounds separate from
the HTTP-order hypothesis, which is cross-checked on S27 actual workers.
"""
from collections import Counter
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import struct
import sys
from types import ModuleType

import read130 as f
from anchor59 import READER, check, pinned, inventory, first, RUNS

B = ("tw130-v1.RHHweQw0/candidate", "6b8a977800fc22cb3277fff06f04cdc670693ab7db30ba81ad7f059bac337e7d")
TARGET = {"request-13": 126, "request-29": 402, "request-00": 448}


def limits(frames, widths):
    """1-based prefill completion, last decode and final MTP1 packet width.

    One request begins decoding at a time. All starts precede all finishes.
    Every active decode emits one packet per step. A final one-row query
    occurs only with one output left. Cross-check all these assumptions.
    """
    starts, ends = [], Counter()
    check(frames[0][2] == 0, "missing prefill")
    for j, (p, _, d, g) in enumerate(frames, 1):
        after = frames[j][2] if j < len(frames) else 0
        delta = after - d
        if delta > 0:
            check(not ends and p and delta == 1, "interleaved or multiple completions")
            starts.append(j)
        stop = max(-delta, 0)
        short = 2*d-g
        check(0 <= short <= stop, "short outside a terminal step")
        if stop:
            for w, n in [(1, short), (2, stop-short)]:
                if n:
                    ends[j, w] += n
    check(len(starts) == sum(ends.values()) == len(widths), "incomplete occupancy")
    need = Counter((len(seq), seq[-1]) for seq in widths.values())
    # Prune the candidate start/end table by necessary constraints only.
    # This never breaks ties between requests with equal length and tail.
    table = {i: {(i+n-1, w) for n, w in need if (i+n-1, w) in ends} for i in starts}
    for _ in range(len(starts)**2+1):
        old = sum(map(len, table.values()))
        for counts, field in ((ends, lambda i, e: e), (need, lambda i, e: (e[0]-i+1, e[1]))):
            for key, count in counts.items():
                can = [i for i in starts if any(field(i, e) == key for e in table[i])]
                must = [i for i in can if len(table[i]) == 1]
                check(len(must) <= count <= len(can), "impossible packet assignment")
                if len(can) == count or len(must) == count:
                    for i in can:
                        table[i] = {e for e in table[i] if
                                    (field(i, e) == key) == (len(can) == count or i in must)}
                        check(table[i], "empty window")
        if sum(map(len, table.values())) == old:
            break
    choices = {k: [i for i in starts if (i+len(seq)-1, seq[-1]) in table[i]]
               for k, seq in widths.items()}
    return starts, ends, choices


def validate(starts, ends, widths, chosen):
    return (sorted(chosen.values()) == starts and set(chosen) == set(widths)
            and Counter((chosen[k]+len(w)-1, w[-1]) for k,w in widths.items()) == ends)


def locate(frames, widths, position, starts):
    packet = next(i for i, n in enumerate(accumulate(widths)) if n >= position)
    steps = [s+packet for s in starts]
    kinds = set()
    for j in steps:
        p, _, d, g = frames[j-1]
        kinds.add("mixed" if p else "full32" if (d,g)==(32,64) else
                  "ragged" if g < d*2 else "smaller")
    return dict(packet=packet+1, width=widths[packet], offset=position-1-sum(widths[:packet]),
                steps=[min(steps), max(steps)], shapes=sorted(kinds))


def observed(root, frames, widths, client):
    """Verify all four sampler layouts, all 32 step spans and emitted widths."""
    names = {}
    for key in widths:
        prompt = client.read(root/"client"/key/"request.json")["prompt"]
        names[hashlib.sha256(struct.pack("<32768I", *prompt)).hexdigest()] = key
    check(len(names) == len(widths), "prompt aliases")
    ticks = {k: [] for k in widths}
    prev = None
    for rank in range(4):
        source = root/"q38_observe"/("sample-%d.jsonl" % rank)
        head, *events = map(json.loads, source.read_bytes().splitlines())
        check(head["rank"] == rank and head["physical"] == rank+2
              and len(events) >= len(frames), "rank trace")
        batched = [e["rows"] for e in events]
        check(prev is None or prev == batched, "worker disagreement")
        prev = batched
        if rank:
            continue
        for j, (event, log) in enumerate(zip(events[-len(frames):], frames), 1):
            rows = event["rows"]
            pre = [q for _,s,q,_ in rows if s < 32768]
            dec = [q for _,s,q,_ in rows if s >= 32768]
            check(tuple(log) == (len(pre),sum(pre),len(dec),sum(dec)), "worker geometry")
            for slot, ((key,s,q,_), result) in enumerate(zip(rows,event["results"])):
                request = names[key]
                if s+q >= 32768:
                    ticks[request].append((j,slot,result[0]))
    out = {}
    for k, seq in ticks.items():
        out[k] = seq[0][0]
        check([t[0] for t in seq] == list(range(out[k], out[k]+len(widths[k])))
              and [t[2] for t in seq] == widths[k], "SSE to worker mapping")
    return out, ticks


def arm(fc, d, name_pin, guard):
    name,pin = name_pin
    root = d.parent/name
    check(inventory(root.parent) == pin and fc.read(root.parent/"exit_code") == 0, "owner")
    frames = f.geometry(fc, root)
    check(frames, "non-contiguous logs")
    result = fc.read(root/"client/CLIENT_RESULT.json")
    rows = {k: fc.case(root/"client"/k, result["measured"][i], 32768, True)
            for i,k in enumerate(f.MEASURED)}
    widths = {k:r["widths"] for k,r in rows.items()}
    starts, ends, choices = limits(frames, widths)
    by_first = sorted(rows, key=lambda k: rows[k]["first"])
    check(len(set(rows[k]["first"] for k in rows)) == 32, "arrival tie")
    order = dict(zip(by_first,starts))
    fits = validate(starts,ends,widths,order)
    out = dict(steps=len(frames), http_order_fits=fits, unique_start_bound=sum(
        len(c)==1 for c in choices.values()), requests={})
    if guard:
        actual, ticks = observed(root,frames,widths,fc)
        check(validate(starts,ends,widths,actual)
              and all(actual[k] in choices[k] for k in widths), "worker outside bounds")
        out["actual_starts_matching_http_order"] = sum(order[k]==actual[k] for k in widths)
    for k,j in TARGET.items():
        info = locate(frames,widths[k],j,choices[k])
        info["possible_starts"] = choices[k]
        if fits:
            t = order[k]+info["packet"]-1
            info["http_estimate"] = dict(start=order[k], step=t, shape=frames[t-1])
        if guard:
            t,slot,_ = ticks[k][info["packet"]-1]
            info["observed"] = dict(start=actual[k], step=t, slot=slot, shape=frames[t-1])
        out["requests"][k] = info
    return out,rows


def run(d):
    fc = ModuleType("free_compare")
    exec(compile(pinned(d/"tw19wd/free_compare.py",READER), "<free_compare>", "exec"),vars(fc))
    out, rows = {}, {}
    for side, entry in (("A",RUNS["A"]),("B",B),("A27",RUNS["A27"]),("C27",RUNS["C27"])):
        out[side], rows[side] = arm(fc,d,entry,side.endswith("27"))
    check(all(len({r[k]["request"] for r in rows.values()})==1 for k in f.MEASURED), "requests")
    cuts = {}
    for k,j in TARGET.items():
        a,b = (rows[s][k] for s in ("A","B"))
        check(first(a["ids"],b["ids"]) == j, "first split changed")
        w = fc.first_diff(a["widths"],b["widths"])
        cuts[k] = dict(position=j, first_width_change=None if w is None else 1+sum(a["widths"][:w-1]))
    return dict(arms=out, cuts=cuts, worker_observed_only=["A27","C27"],
                assumptions="Continuous active decode, one packet per step, short final query iff final packet width one. Starts are outer bounds. HTTP order is a hypothesis.",
                same_schedule_certified=False, causal_attribution=False, numerical_gate_passed=False,
                performance_credit=False, formal=False)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), sort_keys=True))
