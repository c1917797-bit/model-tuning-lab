"""Reconcile per-forward allocator stats, trim and observed replay calls."""
from pathlib import Path
import hashlib
import json
import sys
from coverage238 import reconcile
from risk138 import PAT


def summarize(frames, events):
    active = [e for e in events if e["n"]]
    if len(active) != len(frames):
        raise ValueError("coverage")
    cuts = [e for e in events if e["trim"] is not None]
    if len(cuts) != 1:
        raise ValueError("one trim per rank")
    cut = cuts[0]
    groups = {"decode": [], "prefill": [], "mixed": []}
    by_step = []
    for frame, e in zip(frames, active, strict=True):
        step, contexts, ctx, decodes, gen = frame
        if ctx + gen != e["n"] or bool(contexts) != bool(ctx) or bool(decodes) != bool(gen):
            raise ValueError("frame rows")
        category = "decode" if not contexts else "mixed" if decodes else "prefill"
        a, b = e["before"], e["after"]
        if not (a["alloc"] == a["peak"] <= b["peak"] and
                0 <= e["replays"] and b["reserved_peak"] >= b["peak"]):
            raise ValueError("counters")
        data = dict(step=step, n=e["n"], index=e["index"], phase=category,
                    peak=b["peak"], delta=b["peak"]-a["alloc"],
                    free=min(a["free"], b["free"]), replay=e["replays"],
                    reserved=b["reserved_peak"])
        by_step.append(data)
        groups[category].append(data)
    if not all(groups.values()):
        raise ValueError("missing phase")
    result = {}
    for key, group in groups.items():
        result[key] = dict(count=len(group), replay_steps=sum(bool(x["replay"]) for x in group),
                           replay_calls=sum(x["replay"] for x in group),
                           highest=max(group, key=lambda x:x["peak"]),
                           max_delta=max(group, key=lambda x:x["delta"]),
                           lowest_free=min(group,key=lambda x:x["free"]))
    result["trim"] = dict(index=cut["index"], n=cut["n"],
                          reserved_drop=cut["trim"]["reserved"]-cut["before"]["reserved"],
                          free_gain=cut["before"]["free"]-cut["trim"]["free"])
    return result


def read(job, stage=239):
    receipt = json.loads((job / "result.json").read_bytes())
    root = job.parent / receipt["owner"] / "candidate"
    frames = [tuple(map(int, row)) for row in PAT.findall(
        (root / "server.stdout").read_text(errors="replace"))]
    ranks, details = [], []
    counters = receipt["counters"]
    if [c["rank"] for c in counters] != list(range(4)) or len({c["pid"] for c in counters}) != 4:
        raise ValueError("rank identities")
    for c in counters:
        head = json.loads((root / "q38_weave" / f'rank-{c["rank"]}.jsonl').read_bytes().splitlines()[0])
        if (head["rank"], head["pid"]) != (c["rank"], c["pid"]):
            raise ValueError("rank owner")
        raw = (root / f'mem{stage}-{c["pid"]}.jsonl').read_bytes()
        if hashlib.sha256(raw).hexdigest() != c["sha"]:
            raise ValueError("memory digest")
        events = [json.loads(row) for row in raw.splitlines()]
        if [e["index"] for e in events] != list(range(c["events"])):
            raise ValueError("sequence")
        ranks.append([e["n"] for e in events])
        summary = summarize(frames, events)
        if stage == 241:
            row, = [r for r in receipt['markers'] if r['pid']==c['pid']]
            if (row["probe"] != (945<<20) or row["before"] < (953<<20)
                    or row["before"] <= row["during"] or row["released"] <= row["during"]):
                raise ValueError("unverified allocation")
            summary["post_capture"] = row
            cuts = [e for e in events if e["transition"] is not None]
            candidates = [e for e in events if e["index"] >= summary["trim"]["index"]
                          and 7168 <= e["n"] <= 8064 and e["n"]%2]
            if cuts != candidates[:1]:
                raise ValueError("unexpected transition")
            summary["transition"] = [(e["index"],e["n"],e["before"]["free"]-e["transition"]["free"]) for e in cuts]
        if stage == 240:
            summary["held_all"] = all(e["held"] == (480<<20) and not e["released"] for e in events)
            summary["first_relief"] = next((e["index"] for e in events if e["released"]), None)
            if any(summary[k] != c[k] for k in ("held_all","first_relief")):
                raise ValueError("pressure receipt")
        last = 0
        summary["retries"] = []
        for e in events:
            if e["after"]["retries"] != last:
                summary["retries"].append([e["index"],e["n"],last,e["after"]["retries"]])
                last=e["after"]["retries"]
        details.append(summary)
    return dict(coverage=reconcile(frames, ranks), details=details,
                formal=False,lossless=False)


if __name__ == "__main__":
    print(json.dumps(read(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else 239), sort_keys=True))
