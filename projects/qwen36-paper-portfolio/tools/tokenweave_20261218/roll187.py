"""Audit only a contiguous paired MMLU prefix. Never combine scores across builds."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import catalog187 as cat
from pair186 import audit,KEY,WHEEL
from q64_audit import check,read,digest

STAGES=(13,*range(14,123,3))


def interval(i):
    check(i in STAGES,"stage")
    offset=(i-13)*128
    return offset,min(14042,offset+(128 if i==13 else 384))


def prefix(present):
    check(set(present)==set(STAGES[:len(present)]) and len(set(present))==len(present),"gap or repeat")
    return STAGES[:len(present)]


def packet_hash(body):
    return sha256(json.dumps(body,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def match_packets(bodies,expected,count):
    cursor=0
    for b,h in zip(bodies,expected,strict=True):
        check(len(b["prompt"])==min(32,count-cursor) and packet_hash(b)==h,"packet drift")
        cursor+=len(b["prompt"])
    check(cursor==count,"coverage")


def metrics(a,b,n,losses):
    check(0<=a<=n and 0<=b<=n and max(a-b,0)<=len(losses)<=min(a,n-b),"counts")
    return dict(correct=[a,b],loss_pp=100*(a-b)/n,relative_loss_pct=100*(a-b)/a if a else None,
                lost=losses)


def summarize(pairs):
    check(len({x["profile"] for x in pairs})==len({x["version"] for x in pairs})==1,"mixed builds or profiles")
    n=sum(p["count"] for p in pairs)
    def totals(field):
        return [sum(p[key][field] for p in pairs) for key in ("native","candidate")]
    details={}
    for p in pairs:
        for reason,values in p["diagnostic_ordinals"].items():
            details.setdefault(reason,[]).extend(values)
    lost=[j for p in pairs for j in p["frozen_lost"]]
    aux=sorted(j for reason in ("explicit_loss","correct_to_length","correct_to_unparsed")
               for j in details.get(reason,[]))
    return dict(version=pairs[0]["version"],count=n,exact=n-sum(len(p["different_ids"]) for p in pairs),
                parsed=totals("accepted"),truncated=totals("length"),conflicts=totals("conflict"),
                frozen=metrics(*totals("frozen_correct"),n,lost),
                diagnostic=metrics(*totals("final_correct"),n,aux),diagnostic_ordinals=details,
                changed_both_first_missing=sum(p["groups"].get("changed_both_first_missing",0) for p in pairs),
                indices=[p["index"] for p in pairs],receipts=[p["receipt"] for p in pairs])


def snapshot(job,packets,k,through=None):
    legacy=job.parent/cat.JOB
    check(job.name=="tw180-release.PXYluumt" and job.resolve(strict=True)==job
          and digest(job/"launch.sha256")==KEY and digest(legacy/"launch.sha256")==cat.KEY,"jobs")
    check(k in (32,64) and len(packets)==439 and cat.packet_digest(packets)==cat.EXPECTED,"inputs")
    # Ignore a live, unsealed arm. Validation against earlier pins is done below.
    sealed={}
    for source in (legacy,job):
        for f in (source/str(k)).glob("part-*/results.sha256"):
            i=int(f.parent.name.split("-")[-1])
            check(i not in sealed and (source==legacy)==(i<20) and
                  f.parent.name==f"part-{i:03d}","overlap or wrong build")
            sealed[i]=(source,digest(f))
    stages=prefix(sealed)
    if through is not None:
        check(through in stages, "unsealed boundary")
        stages=stages[:stages.index(through)+1]
    check(len(stages)>=3,"legacy prefix")
    parts=[]
    owners=set()
    for i in stages:
        source,pin=sealed[i]
        folder=source/str(k)/f"part-{i:03d}"
        plan=read(folder/"plan.json")
        a,b=interval(i)
        hashes=packets[a//32:(b+31)//32]
        check(plan["packets"]==hashes and plan["index"]==i and plan["concurrency"]==32
              and plan["spec"]["first_ordinal"]==1483+a and plan["spec"]["count"]==b-a,"plan")
        if i>=20:
            check(plan["mode"]=="measure" and plan["wheel"]==WHEEL and plan["release"]==KEY,"wheel")
        part=audit(source,k,i,pin)
        for arm,sub in (("A","native"),("B","candidate")):
            score=read(folder/(arm+".score.json"))
            owner=score["owner"]
            check(owner not in owners and score["spec"]==plan["spec"],"owner or spec")
            owners.add(owner)
            root=source.parent/owner/sub
            bodies=[read(p/"REQUEST.json") for p in sorted(root.glob("batch-*"))]
            match_packets(bodies,hashes,b-a)
        check(digest(folder/"results.sha256")==pin,"changed during audit")
        parts.append(part)
    coverage=sum(p["count"] for p in parts)
    check(coverage==interval(stages[-1])[1],"ordinal coverage")
    return dict(profile=k,covered=coverage,remaining=14042-coverage,
                through=stages[-1],next_index=STAGES[len(parts)] if coverage<14042 else None,
                builds=[summarize(group) for group in (parts[:3],parts[3:]) if group],
                packets_checked=(coverage+31)//32,formal=False,lossless=False)


if __name__=="__main__":
    job,mapping,k,*limit=sys.argv[1:]
    check(len(limit)<=1,"arguments")
    print(json.dumps(snapshot(Path(job),read(Path(mapping)),int(k),int(limit[0]) if limit else None),sort_keys=True,allow_nan=False))
