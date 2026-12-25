"""Evaluate the free S196 run against S180 A32, B32 and independent A64.
Report changes and activity separately. No outputs or token IDs leave the host.
"""
import json
from pathlib import Path
import sys
from q64_audit import check,read,digest,closed,check_list
from align192 import geometry
from pair186 import audit

PINS={32:"3bb1b488c1a58faf9a05f752aad76108486b4b0e7577be94d7dee1d60d6d7ed3",
      64:"1ffd631cae7e8ced3df1aac48b8c276dd6d552c2151a163e301df922bb9e43fb"}


def split(previous,current):
    before=set(previous)
    after=set(current)
    check(len(before)==len(previous) and len(after)==len(current),"duplicate")
    return dict(recovered=sorted(before-after),retained=sorted(before&after),introduced=sorted(after-before))


def report(job,receipt):
    result=read(receipt)
    owner=job.parent/result["owner"]
    check(owner.resolve(strict=True)==owner and owner.parent==job.parent and
          result["reference"]==PINS[32] and result["profile"]==32 and
          result["manifest"]==digest(owner/"candidate.sha256"),"trial")
    closed(owner)
    check_list(owner,owner/"candidate.sha256",full=False)
    roots=[]
    for k in (32,64):
        outcome=audit(job,k,71,PINS[k])
        if k==32:
            before=outcome["different_ids"]
        for a in ("AB" if k==32 else "A"):
            src=read(job/str(k)/"part-071"/(a+".score.json"))
            roots.append(job.parent/src["owner"]/("native" if a=="A" else "candidate"))
    roots.append(owner/"candidate")
    frames=[geometry(x) for x in roots]
    check(all(len(x)==12 for x in frames),"packet count")
    diffs=[[] for _ in range(3)]
    exceptions=[]
    for packet in zip(*frames,strict=True):
        check(len({(p["first"],p["request"]) for p in packet})==1,"request")
        start=packet[0]["first"]
        prior=[len(x) for x in diffs]
        choices=[read(x/f"batch-{start:05d}"/"RESPONSE.json")["choices"] for x in roots]
        check(all(len(x)==32 for x in choices),"rows")
        for j,rows in enumerate(zip(*choices,strict=True)):
            check(all(row["index"]==j for row in rows),"order")
            for idx in range(3):
                if rows[idx]["token_ids"]!=rows[3]["token_ids"]:
                    diffs[idx].append(start+j)
        changes=[len(d)-v for d,v in zip(diffs,prior,strict=True)]
        if any(changes) or not all(p==packet[0] for p in packet):
            exceptions.append(dict(start=start,changes=changes,
                counts=[[s[0] for s in f["prefill"]] for f in packet],
                full_match=[p==packet[3] for p in packet[:3]]))
    check(diffs[:2]==[x["different"] for x in result["versus_AB"]],"response replay")
    trace=result["trace"]
    check(trace==list(map(json.loads,(owner/"candidate/burst.jsonl").read_text().splitlines())),"events")
    attempts=[r for r in trace if r["reason"]=="collect"]
    return dict(receipt=digest(receipt),owner=owner.name,changed_vs_A32_B32_A64=list(map(len,diffs)),
                diagnostic_only=True,**split(before,diffs[0]),exceptions=exceptions,
                attempted=len(attempts),productive=sum(r["added"]>0 for r in attempts),
                added=sum(r["added"] for r in attempts),lossless=False)


if __name__=="__main__":
    print(json.dumps(report(*map(Path,sys.argv[1:])),sort_keys=True))
