"""Audit only 0.2.0 measure answers and their own A. Never replace a failed pair."""
from pathlib import Path
import json
import sys
import catalog187
import pair186 as p
from q64_audit import check,read,digest
from roll187 import STAGES,interval,summarize,match_packets
from review195 import pair
from census199 import LAUNCH,SPLIT

PIN="d9228ac7b74c054b14828ada4890336bf2fc881be8951ff89000fe3dcf776b6e"
OLD="continuation-48h-20261224T090302Z.xcQBvQAK"


def supplement(job,prior,packets,k,i):
    check(k in (32,64) and i in (13,14,17),"supplement scope")
    folder=job/str(k)/f"part-{i:03d}"
    src=prior/str(k)/folder.name
    plan=read(folder/"plan.json")
    original=read(src/"plan.json")
    a,b=[read(folder/(arm+".score.json")) for arm in "AB"]
    ref=digest(src/"results.sha256")
    receipt=p.manifest(folder,[a["owner"],b["owner"]])
    p.audit(prior,k,i,ref)
    check(read(src/"A.score.json")==a and a["arm"]=="A" and b["arm"]=="B"
          and plan==dict(original,window=digest(job.parent/"window.json"),plugins=plan["plugins"],
                         baseline=ref,mode="measure",supplement=PIN,release=p.KEY,wheel=p.WHEEL)
          and a["spec"]==b["spec"]==original["spec"] and b["release"]==p.KEY and b["wheel"]==p.WHEEL,
          "deployment")
    base=prior.parent/a["owner"]/"native"
    trial=job.parent/b["owner"]/"candidate"
    left=read(base/"ENTRY_PLAN.json")
    right=read(trial/"ENTRY_PLAN.json")
    args=left["argv"].copy()
    args[args.index("--port")+1]=str(right["port"])
    check(args==right["argv"] and not left["plugin_env"] and not left["plugin_hashes"]
          and right["base_env_sha"]==left["base_env_sha"]==plan["environment"]
          and left["generation"]==right["generation"]==plan["generation"]
          and right["plugin_env"]["Q38_WEAVE_MODE"]=="measure"
          and right["common_window"]==plan["window"] and right["plugin_hashes"]==plan["plugins"]
          and right["wheel"]==p.WHEEL and right["code"]==p.KEY,"entry drift")
    start,end=interval(i)
    for root in (base,trial):
        match_packets([read(x/"REQUEST.json") for x in sorted(root.glob("batch-*"))],
                      packets[start//32:end//32],end-start)
    x=p.extract(prior,folder,k,i,"A",a)
    y=p.extract_supplement(job,folder,k,i,b)
    result=p.compare(x,y)
    prev=read(folder/"compare.json")
    check(result["different_ids"]==prev["different_ids"] and result["frozen_lost"]==prev["frozen"]["lost"]
          and result["frozen_won"]==prev["frozen"]["won"] and result["count"]==end-start
          and receipt==digest(folder/"results.sha256"),"recheck")
    return dict(result,profile=k,index=i,version="0.2.0",receipt=receipt)


def finish(job):
    main=job.parent/"tw195-resume.4gXHL2fW"
    old=main.parent.parent/OLD
    orig=old/catalog187.JOB
    prev=old/"tw180-release.PXYluumt"
    check(digest(job/"launch.sha256")==PIN and digest(job/"fill200.py")==(
          job/"launch.sha256").read_text().split()[0] and digest(main/"launch.sha256")==LAUNCH
          and read(main/"handoff.json")["sealed"]==SPLIT and not read(main/"handoff.json")["partial"]
          and read(main/"terminal.json")["reason"]=="catalog-complete-rejected"
          and read(job/"terminal.json")["reason"]=="supplement-collected-review-required","incomplete")
    mapping=read(main/"map.json")
    check(len(mapping)==439 and catalog187.packet_digest(mapping)==catalog187.EXPECTED,"mapping")
    result={}
    for k in (32,64):
        parts=[]
        for i in STAGES:
            if i<20:
                row=supplement(job,orig,mapping,k,i)
            elif i<=95:
                folder=prev/str(k)/f"part-{i:03d}"
                row=p.audit(prev,k,i,digest(folder/"results.sha256"))
                start,end=interval(i)
                check(read(folder/"plan.json")["packets"]==mapping[start//32:end//32],"prior catalog")
            else:
                row=pair(prev,main,mapping,k,i,False)
                check(row==read(main/f"q{k}-{i:03d}.result.json"),"late result")
            parts.append(row)
        s=summarize(parts)
        check(s["count"]==14042 and s["version"]=="0.2.0" and s["indices"]==list(STAGES)
              and (k==64 or 9134 in s["frozen"]["lost"]),"lost evidence")
        result[str(k)]=s
    return dict(profiles=result,lossless=False,accepted=False,formal=False)


if __name__=="__main__":
    print(json.dumps(finish(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
