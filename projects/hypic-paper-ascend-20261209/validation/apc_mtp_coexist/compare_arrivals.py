"""Contrast two qualified compiled HYPIC runs with one change in input arrival order."""
from collections import Counter
import json
from pathlib import Path
import sys

from analyze_schedule import read_arm, first_diff, require
from audit_fx import audit as check_fx
from audit_sample import audit as check_samples, read_trace
from ordered_client import verify_order
from q38_sample import digest


def read(path):
    return json.loads(path.read_bytes())


def rejected(arm):
    result = []
    for rank in range(4):
        records = [json.loads(x) for x in
                   (arm/"q38_apc_mtp"/f"rank-{rank}.jsonl").read_bytes().splitlines()]
        require(len(records)==34 and records[1]["event"]=="build","partial hook coverage")
        for r in records[2:]:
            require(r["event"]=="trial" and len(r["spans"])==1,"unexpected packing")
            for name, value in r["checks"].items():
                if value != "served_exact":
                    result.append([rank, name, value, r["spec_requests"], r["width"], r["spans"][0]["packed"]])
    return result


def emitted(trace):
    by_key = {}
    for step, frame in enumerate(trace):
        width = len(frame["rows"])
        mixed = any(x[1]<32768 for x in frame["rows"])
        for slot, (row, result) in enumerate(zip(frame["rows"],frame["results"])):
            key, start, length, drafts = row
            if start + length < 32768:
                continue
            seen = by_key.setdefault(key, [])
            n, accepted = result[:2]
            for i in range(min(n,512-len(seen))):
                role = ("prefill" if start < 32768 else "direct" if drafts == 0 else
                        "rejected" if not accepted else "bonus" if i else "accepted")
                seen.append(dict(slot=slot, step=step, batch=width, mixed=mixed,
                                 role=role, start=start, length=length))
    require(len(by_key)==34 and all(len(v)==512 for v in by_key.values()),"token to sample mapping")
    return by_key


def audit(native, ordered, free):
    arms = [native, ordered, free]
    identity = [read_arm(d) for d in arms]
    require(identity[0][0] == identity[1][0] == identity[2][0], "server arguments or environment")
    o,f = [read(d/"ENTRY_PLAN.json") for d in arms[1:]]
    require(not o["simultaneous"] and f["simultaneous"] and o["spec"]["ordered_ms"]==30
            and {k:v for k,v in o["spec"].items() if k!="ordered_ms"}==f["spec"]
            and o["plugin_hashes"]==f["plugin_hashes"] and o["launcher_sha"]==f["launcher_sha"],
            "plugin drift")
    require(verify_order(native/"client",ordered/"client")["diagnostic_match"], "control not reproduced")
    reports = [check_samples(d) for d in arms[1:]]
    hooks = [check_fx(d) for d in arms[1:]]
    require(hooks[0]==hooks[1], "changed implementation or frame count")
    source, trial = [emitted(read_trace(d/"q38_sample")) for d in arms[1:]]
    excluded = [rejected(d) for d in arms[1:]]
    differences = []
    first_slots = 0
    for i,(a,b,c) in enumerate(zip(*(item[1] for item in identity))):
        require(a["request"] == b["request"] == c["request"] and a["ids"] == b["ids"], "control drift")
        delta = first_diff(b["ids"],c["ids"])
        if i<2:
            require(delta is None, "warmup drift")
            continue
        key = digest(read(free/"client"/f"request-{i-2:02}"/"request.json")["prompt"])
        left, right = source[key], trial[key]
        first_slots += left[0]["slot"]==right[0]["slot"]
        if delta is not None:
            x,y = left[delta],right[delta]
            differences.append(dict(request=i-2, token=delta+1, probe_roles=[x["role"],y["role"]],
                                    slots=[x["slot"],y["slot"]], widths=[x["batch"],y["batch"]],
                                    pure_decode=not (x["mixed"] or y["mixed"]),
                                    same_start_and_length=(x["start"],x["length"])==(y["start"],y["length"])))
    return dict(control_exact=32, free_exact=32-len(differences), first_slot_matches=first_slots,
                same_rejections=sorted(excluded[0])==sorted(excluded[1]),
                ordered_rejections=excluded[0], free_rejections=excluded[1],
                sample_reports=reports, differences=differences,
                pure_decode=sum(d["pure_decode"] for d in differences),
                different_slots=sum(a!=b for a,b in (d["slots"] for d in differences)),
                roles=Counter("/".join(d["probe_roles"]) for d in differences),
                causal_attribution=False, formal_performance=False)


if __name__=="__main__":
    print(json.dumps(audit(*(Path(s) for s in sys.argv[1:])), sort_keys=True))
