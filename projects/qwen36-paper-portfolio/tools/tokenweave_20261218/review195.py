"""Verify the frozen prefix, carry a split native arm and join per-build counts."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import catalog187
import pair186
from q64_audit import check,read,digest
from roll187 import STAGES,interval,match_packets,snapshot,summarize

OLD_WINDOW="84e8219db11a5eb2b770e11da89266a96514b332edf1eb4e176170967ca1266c"
NEW_WINDOW="606c04862e26ad74fe4a5dcafc68528444df9111f3c06c1afe81cb642b8cee44"
FUTURE=[i for i in STAGES if i>=74]


def inventory(facts):
    # A32, A64, B32, B64. No gaps, unscored owner or unsealed pair.
    flags=[]
    sealed={"32":[],"64":[]}
    partial={}
    for i in FUTURE:
        for k in (32,64):
            state=facts[k,i]
            check(state in ("done","A","empty"),"unexpected state")
            if state=="done":
                sealed[str(k)].append(i)
            if state=="A":
                check(str(k) not in partial,"multiple partial groups")
                partial[str(k)]=i
        for arm in "AB":
            for k in (32,64):
                flags.append(facts[k,i]=="done" or (arm=="A" and facts[k,i]=="A"))
    check(flags==sorted(flags,reverse=True),"noncontiguous services")
    return dict(sealed=sealed,partial=partial)


def handoff(prior,packets):
    facts={}
    for k in (32,64):
        snap=snapshot(prior,packets,k)
        check(snap["through"]>=71 and (k==64 or 9134 in snap["builds"][-1]["frozen"]["lost"]),"lost rejection")
        for i in FUTURE:
            p=prior/str(k)/f"part-{i:03d}"
            sealed=(p/"results.sha256").exists()
            for letter in "AB":
                names=list(prior.parent.glob(f"tw180-q{k}-{i:03d}{letter.lower()}.*"))
                file=p/(letter+".score.json")
                check(len(names)==int(file.exists()),"unscored predecessor")
                if names:
                    check(names[0].name==read(file)["owner"] and read(names[0]/"exit_code")==0,"owner")
            check(sealed==(p/"B.score.json").exists(),"unsealed pair")
            facts[k,i]="done" if sealed else "A" if (p/"A.score.json").exists() else "empty"
    return inventory(facts)


def pair(prior,job,packets,k,i,split):
    part=job/str(k)/f"part-{i:03d}"
    src=prior/str(k)/part.name
    plan=read(part/"plan.json")
    start,end=interval(i)
    hashes=packets[start//32:(end+31)//32]
    check(plan["window"]==NEW_WINDOW and plan["index"]==i and plan["concurrency"]==32
          and plan["packets"]==hashes and plan["wheel"]==pair186.WHEEL and plan["release"]==pair186.KEY
          and plan["mode"]=="measure" and not (src/"results.sha256").exists(),"new plan")
    if split:
        original=read(src/"plan.json")
        check(original["window"]==OLD_WINDOW and dict(original,window=NEW_WINDOW)==plan,"split plan")
    base=pair186.extract

    def audit_arm(j,p,profile,index,arm,score):
        carry=split and arm=="A"
        source=prior if carry else job
        other=job if carry else prior
        check(not list(other.parent.glob(f"tw180-q{k}-{i:03d}{arm.lower()}.*")),"duplicate")
        if carry:
            for name in ("A.log","A.score.json",score["owner"]+".evidence"):
                check(digest(src/name)==digest(p/name),"copied evidence")
        folder=source.parent/score["owner"]/("native" if arm=="A" else "candidate")
        expected=OLD_WINDOW if carry else NEW_WINDOW
        check(read(folder/"ENTRY_PLAN.json")["common_window"]==expected and score["spec"]==plan["spec"],"window")
        match_packets([read(x/"REQUEST.json") for x in sorted(folder.glob("batch-*"))],hashes,end-start)
        return base(source,p,profile,index,arm,score)

    with patch.object(pair186,"extract",audit_arm):
        return pair186.audit(job,k,i,digest(part/"results.sha256"))


def finish(prior,job,packets,original):
    profiles=[]
    for k in (32,64):
        previous=snapshot(prior,packets,k)
        rows=[]
        for i in STAGES[3:]:
            if i<=71 or i in original["sealed"][str(k)]:
                p=prior/str(k)/f"part-{i:03d}"
                result=pair186.audit(prior,k,i,digest(p/"results.sha256"))
            else:
                result=pair(prior,job,packets,k,i,original["partial"].get(str(k))==i)
                check(result==read(job/f"q{k}-{i:03d}.result.json"),"changed result")
            rows.append(result)
        builds=[previous["builds"][0],summarize(rows)]
        check([v["count"] for v in builds]==[896,13146],"coverage")
        profiles.append(dict(profile=k,builds=builds,covered=14042,accepted=False))
    return dict(profiles=profiles,formal=False,lossless=False,accepted=False)


def main(action,old,job,k,i):
    prior=old/"tw180-release.PXYluumt"
    packets=read(job/"map.json")
    check(catalog187.packet_digest(packets)==catalog187.EXPECTED and len(packets)==439,"packets")
    if action=="handoff":
        return handoff(prior,packets)
    original=read(job/"handoff.json")
    check(original["accepted"] is False,"prior decision")
    if action=="pair":
        return pair(prior,job,packets,k,i,original["partial"].get(str(k))==i)
    check(action=="final","action")
    return finish(prior,job,packets,original)


if __name__=="__main__":
    act,old,job,k,i=sys.argv[1:]
    print(json.dumps(main(act,Path(old),Path(job),int(k),int(i)),sort_keys=True,allow_nan=False))
