"""Read-only recomputation of completed S221 stages on the original machine."""
from collections import Counter
import json
from pathlib import Path
import subprocess as sp
import sys
from arrival221 import summarize
from cross213 import rows, diff
from matrix211 import FINAL
from q64_audit import check, digest, read
from read170 import manifest
from review200 import OLD
from review209 import HOMES

NAME = "tw221-probe.v1BBumQt"
PIN = "574be30ee3839a1cd429bfd29853f8ab0c8de6d98d241e83b2b4e62c791bbe44"
ORDER = (122, 71)


def classify(p):
    # Wall-clock timestamps are local to the instrumented engine process.
    check(0 < p["first_intake"] <= p["cumulative_second"] <= p["visible_by_return"] <= p["size"]
          and p["late"] == p["size"] - p["visible_by_return"], "timing")
    if p["cumulative_second"] == p["size"]:
        return "all_taken"
    if p["late"] == 0:
        return "edge_overlap"
    return "late_arrivals"


def inspect(l, v, count):
    check(1 <= count <= len(ORDER), "prefix")
    probe = l/NAME
    check(digest(probe/"launch.sha256") == PIN and read(probe/"identity.json") == read(l/"tw221-claim.json"),
          "observer")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=probe,check=True)
    ref = v/"review-mmlu.json"
    check(digest(ref) == FINAL, "frozen scores")
    stats = read(ref)["profiles"]["32"]
    home = l.parent/"continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"/HOMES[32]
    stages = []
    for i in ORDER[:count]:
        path = probe/f"audit32-{i}.json"
        before = digest(path)
        raw = sp.check_output([sys.executable,"-B",str(probe/"trial221.py"),"audit",PIN,"32",str(i)],
                              cwd=home,timeout=300)
        check(raw == path.read_bytes() and digest(path) == before, "audit drift")
        receipt = json.loads(raw)
        owner = l/receipt["owner"]
        check(owner.name.startswith(f"tw221-q32-{i:03d}-v1bbumqt.") and read(owner/"exit_code")==0
              and not receipt["formal"] and not receipt["lossless"], "phase")
        root = owner/"candidate"
        frames, wire = rows(root)
        file = root/"arrival.jsonl"
        check(digest(file) == receipt["trace"], "observer trace")
        trace = [json.loads(x) for x in file.read_text().splitlines()]
        sizes = [len(read(root/f"batch-{f['first']:05d}"/"REQUEST.json")["prompt"]) for f in frames]
        timing = summarize(trace,sizes,frames)
        check(sum(sizes) == len(wire) == (90 if i==122 else 384), "coverage")
        anchor = l.parent/OLD if i==71 else l
        part = anchor/("tw180-release.PXYluumt" if i==71 else "tw195-resume.4gXHL2fW")/"32"/f"part-{i:03d}"
        cards = [read(part/f"{a}.score.json") for a in "AB"]
        check(manifest(part,[c["owner"] for c in cards]) == stats["receipts"][stats["indices"].index(i)]
              == receipt["reference"], "anchors")
        result = timing["packets"]
        for card,role,record in zip(cards,("native","candidate"),receipt["versus_AB"],strict=True):
            prev, ids = rows(anchor/card["owner"]/role)
            changed = diff(ids,wire)
            check(sorted(changed) == record["different"], "ID deltas")
            for item, x, y, size in zip(result,frames,prev,sizes,strict=True):
                check(x["request"] == y["request"] and x["first"] == y["first"], "prompt")
                group = set(range(x["first"],x["first"]+size))
                check(group <= wire.keys(), "wire")
                item[role] = dict(changed=len(changed & group),lost=sorted(group & set(record["frozen_lost"])),
                                  prefill=[z[0] for z in y["prefill"]],same_steps=x["steps"]==y["steps"])
        stages.append(dict(index=i,receipt=before,timing=timing,counts=Counter(map(classify,result))))
    if count == len(ORDER):
        check(read(probe/"terminal.json")==dict(formal=False,lossless=False) and
              not (probe/"failure.json").exists(), "controller")
    return dict(stages=stages,accepted=False,diagnostic=True)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),sort_keys=True,allow_nan=False))
