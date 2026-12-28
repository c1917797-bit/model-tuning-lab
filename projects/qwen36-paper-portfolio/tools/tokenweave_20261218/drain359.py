"""What reached the second drain after entry? Archived 32K queue diagnostics only.

The wrapper enters before the queue mutex is acquired. Also report the
stricter boundary at the first actual dequeue under that mutex. No waiting,
inference, arrival reconstruction from generated outputs, or A/B rescoring.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import arrival221
import audit334
import gap335
import gaps286
import read221
from align192 import geometry
from capacity223 import FINAL, bound, check, digest, manifest, read
from cross213 import source
from q64_audit import check_list


S221 = "12077ef880cf9bd76fccfdc7589052346ca0f43d107d5596c1c4d3a856bd49fa"


def point(frame, lengths, wave, entry, leave):
    """Count complete prompts, retaining any first-drain scheduler backlog."""
    check(len(wave) == len(lengths) > 1 and 0 < entry <= leave, "packet size or time")
    first = wave[0][0]
    popped = [get for step, _, get in wave if step == first+1]
    take1 = sum(s == first for s, _, _ in wave)
    take2 = len(popped)
    by_entry = sum(t <= entry for _, t, _ in wave)
    by_exit = sum(t <= leave for _, t, _ in wave)
    by_pop = sum(t <= popped[0] for _, t, _ in wave) if popped else by_entry
    check(take1 <= by_entry <= by_pop <= take1+take2 <= by_exit <= len(wave),
          "FIFO visibility or time")
    check(all(entry <= t <= leave for t in popped), "dequeue outside second drain")
    steps = frame["steps"]
    check(len(steps) >= 2 and steps[0][0] <= take1, "first dispatch")
    n1, n2 = steps[0][0], steps[1][0]
    cap = bound(lengths, steps, frame["gap"])
    # The unchunked, known-APC subset alone supports this capacity test.
    if cap is not None:
        check(n2 <= take1+take2-n1, "scheduled beyond consumed frontier")
    return dict(first=frame["first"], size=len(wave), first_taken=take1,
                first_scheduled=n1, second_taken=take2, second_scheduled=n2,
                queue_at_entry=by_entry-take1, taken_after_entry=take1+take2-by_entry,
                taken_after_first_pop=take1+take2-by_pop, unconsumed_at_exit=by_exit-take1-take2,
                enqueued_after_exit=len(wave)-by_exit, second_backlog=take1-n1,
                second_capacity=None if cap is None else cap["capacity"],
                requires_new_add_at_entry=None if cap is None else n2 > by_entry-n1,
                requires_new_add_at_first_pop=None if cap is None else n2 > by_pop-n1)


def packets(trace, frames, sizes):
    arrival221.summarize(trace, list(map(len, sizes)), frames)
    drains = {r["step"]:r for r in trace}
    events = [(r["step"], put, get) for r in trace for put,get in r["arrivals"]]
    result = []
    pos = 0
    for frame, lengths in zip(frames, sizes, strict=True):
        wave = events[pos:pos+len(lengths)]
        pos += len(lengths)
        d = drains[wave[0][0]+1]
        result.append(point(frame, lengths, wave, d["begin"], d["end"]))
    return result


def trace333(recv, pop, steps):
    """Translate the S334-checked binary records. Absent polls are not invented."""
    arrivals = {}
    for rx, out in zip(recv, pop, strict=True):
        check(rx[0] == out[0] and rx[1] == out[1], "S333 instance")
        arrivals.setdefault(out[4], []).append((rx[7], out[3]))
    check(list(arrivals) == [s[3] for s in steps], "S333 poll order")
    result = []
    for _, pid, _, serial, enter, leave, _, _, n in steps:
        check(n == len(arrivals[serial]), "S333 count")
        result.append(dict(pid=pid, step=serial, begin=enter, end=leave, arrivals=arrivals[serial]))
    return result


def archives(l):
    summary = l/"tw225-queue.wXAqAq4o/summary.json"
    check(digest(summary) == S221, "S221 summary")
    for idx, stage in zip(read221.ORDER, read(summary)["stages"], strict=True):
        audit = l/read221.NAME/f"audit32-{idx}.json"
        check(idx == stage["index"] and digest(audit) == stage["receipt"], "S221 receipt")
        ref = read(audit)
        owner = l/ref["owner"]
        check(digest(owner/"candidate.sha256") == ref["manifest"] and
              digest(owner/"candidate/arrival.jsonl") == ref["trace"], "S221 hashes")
        check_list(owner, owner/"candidate.sha256", full=False)
        yield "S221", idx, owner, None
    # S226 is ordinary polling. S228 changed thread switching, so keep it separate.
    for stage, name in zip(("S226","S228"), gaps286.review(l), strict=True):
        check(name.startswith("tw"+stage[1:]+"-"), "clock stage")
        yield stage, 71, l/name, None
    gap335.controls(l)
    yield "S287", 71, l/read(l/"tw287-path.UEgHPX8I/audit.json")["owner"], None
    proof = l/"tw334-review.l6ekjhmD/eval.json"
    gap335.trial(l, proof)
    owner = l/read(proof)["owner"]
    records = [audit334.rows(owner/"candidate"/f"q333_{name}.bin") for name in ("recv","pop","step")]
    yield "S333", 122, owner, trace333(*records)


def references(l, review):
    check(digest(review) == FINAL, "MMLU seal")
    ref = read(review)["profiles"]["32"]
    result = {}
    for idx in (71,122):
        job = source(l, idx)
        part = job/"32"/f"part-{idx:03d}"
        cards = [read(part/(arm+".score.json")) for arm in "AB"]
        check(manifest(part, [r["owner"] for r in cards]) == ref["receipts"][ref["indices"].index(idx)],
              "frozen pair")
        groups = []
        for card, role in zip(cards, ("native","candidate"), strict=True):
            owner = job.parent/card["owner"]
            check_list(owner, part/(card["owner"]+".evidence"), full=True)
            groups.append(geometry(owner/role))
        result[idx] = groups
    return result


def counts(rows):
    known = [r for r in rows if r["second_capacity"] is not None]
    return dict(packets=len(rows), prompts=sum(r["size"] for r in rows),
                consumed_after_entry=sum(r["taken_after_entry"] for r in rows),
                consumed_after_first_pop=sum(r["taken_after_first_pop"] for r in rows),
                packets_crossing_entry=sum(r["taken_after_entry"] > 0 for r in rows),
                packets_crossing_first_pop=sum(r["taken_after_first_pop"] > 0 for r in rows),
                eligible=len(known), unknown=len(rows)-len(known),
                predicted_from_entry=sum(r["second_scheduled"] == min(
                    r["queue_at_entry"]+r["second_backlog"], r["second_capacity"]) for r in known),
                entry_changes=sum(r["requires_new_add_at_entry"] for r in known),
                first_pop_changes=sum(r["requires_new_add_at_first_pop"] for r in known),
                entry_changes_vs_native=sum(r["requires_new_add_at_entry"] and
                    r["native_second"] != r["second_scheduled"] for r in known),
                short_at_exit=sum(r["second_scheduled"] < r["second_capacity"] for r in known))


def audit(l, review):
    ref = references(l, review)
    groups = []
    for stage, idx, owner, trace in archives(l):
        check(owner.resolve(strict=True) == owner and owner.parent == l and
              read(owner/"exit_code") == 0, "archive identity")
        root = owner/"candidate"
        if trace is None:
            trace = [json.loads(v) for v in (root/"arrival.jsonl").read_bytes().splitlines()]
        frames = geometry(root)
        sizes = []
        for f, a, b in zip(frames, *ref[idx], strict=True):
            check(f["first"] == a["first"] == b["first"] and
                  f["request"] == a["request"] == b["request"], "inputs")
            path = root/f"batch-{f['first']:05d}"/"REQUEST.json"
            sizes.append(list(map(len, read(path)["prompt"])))
        rows = packets(trace, frames, sizes)
        for row, a, b in zip(rows, *ref[idx], strict=True):
            row.update(native_second=a["steps"][1][0], release_second=b["steps"][1][0])
        groups.append(dict(stage=stage, shard=idx, rows=rows, counts=counts(rows)))
    all_rows = [r for g in groups for r in g["rows"]]
    check(len(groups) == 6 and len(all_rows) == 54, "diagnostic coverage")
    return dict(profile=32, reference=FINAL, observations=groups, totals=counts(all_rows),
                repeated_inputs=True, historical_AB_queue_known=False,
                snapshot_executed=False, npu=False, formal=False, lossless=False)


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])), sort_keys=True, allow_nan=False))
