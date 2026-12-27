"""Recheck the original-vs-diagnostic wire and the two independent stock services."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import subprocess as sp

from cross213 import rows,diff,first_diff,check,read,digest
import ingress281


def summarize(base,now):
    changed=sorted(diff(base,now))
    return dict(exact=len(base)-len(changed),
                first_token=sum(first_diff(base[i][0],now[i][0])==1 for i in changed),
                changed_sha256=sha256(json.dumps(changed).encode()).hexdigest())


def forecast(prompts):
    numbers=list(map(len,prompts))
    check(len(numbers)==32 and all(2<n<896 for n in numbers),"cold packet")
    result=[]
    placed=0
    while numbers:
        gen=2*placed
        pre=0
        count=0
        while numbers and gen+pre+numbers[0]<=8064:
            pre+=numbers.pop(0)
            count+=1
        check(count,"oversize")
        result.append([count,pre,placed,gen])
        placed+=count
    return result


def compare(user,job,profile,stage):
    trial,trial_id=((14,1731) if profile==32 else (17,2122))
    home=job.parent
    check(job.name.startswith(f"tw{stage}-uds.") and job.resolve()==job,"stage")
    who=read(job/"identity.json")
    check(who==read(home/f"tw{stage}-claim.json") and who["folder"]==job.name and
          who["launch"]==digest(job/"launch.sha256"),"scope")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=job,check=True)
    check(read(job/"terminal.json")==dict(formal=False,lossless=False,last="B1",matched=True)
          and not (job/"failure.json").exists(),"not all checks completed")
    prev=home.parent/"continuation-48h-20261224T090302Z.xcQBvQAK"
    part=home/"tw200-fill.Sf0MITCl"/str(profile)/f"part-{trial:03d}"
    old=read(part/"A.score.json")
    prior=read(part/"B.score.json")
    oldroot=prev/old["owner"]/"native"
    oldsteps,base=rows(oldroot)
    check(len(base)==384 and len(oldsteps)==12 and not any(x["gap"] for x in oldsteps),"reference")
    lost=[x["ordinal"] for x,y in zip(old["scored"],prior["scored"],strict=True)
          if x["correct"] and not y["correct"]]
    check(lost==[trial_id],"selection")
    initial=None
    owners=set()
    out={}
    for arm in ("A1","A2","B1"):
        stamp=job/f"{arm}.json"
        rec=read(stamp)
        parent=home/rec["owner"]
        root=parent/("candidate" if arm=="B1" else "native")
        check(rec["arm"]==arm and rec["count"]==384 and rec["launch"]==who["launch"]
              and rec["reference"]==digest(part/"results.sha256") and read(parent/"exit_code")==0
              and digest(root/"ENTRY_PLAN.json")==rec["entry"] and parent.name not in owners,"binding")
        owners.add(parent.name)
        ep=read(root/"ENTRY_PLAN.json")
        check(ep["added_env"]==ingress281.EXTRA and ep["argv"][-4:]==ingress281.options(root)
              and ep["middleware_dir"]==str(job/"ingress") and not ep["profiling"] and
              "--enable-log-requests" not in ep["argv"],"stock configuration")
        args=ep["argv"][:-4]
        args[args.index("--port")+1]=0
        common=[args,ep["base_env_sha"],ep["generation"],ep["concurrency"]]
        check(ingress281.review(root)==rec["admission"] and rec["admission"]["prompts"]==[32]*12+[1],"bodies")
        log=(root/"server.stdout").read_text(errors="replace")
        cap,={int(n.replace(",","")) for n in re.findall(r"NPU KV cache size:\s+([0-9,]+) tokens",log)}
        steps,data=rows(root)
        check([x["request"] for x in steps]==[x["request"] for x in oldsteps] and len(data)==384
              and sum(len(y[0]) for y in data.values())==rec["tokens"],"inputs")
        if initial is None:
            initial=data
            frames=steps
            expected=common
            grade=rec["ids_and_grades"]
        check(common==expected and rec["ids_and_grades"]==grade and steps==frames and data==initial,
              "controlled difference")
        check(sorted(diff(base,data))==rec["original"]["changed"] and
              ingress281.shape(steps)==rec["eligible_rows"] and rec["eligible_rows"],"eligibility")
        info=rec["audit_proof"]
        if arm=="B1":
            check(rec["wheel"]==user and info["resident"]==(692 if profile==64 else 0)
                  and len(set(info["pids"]))==4 and len(info["projection_rows"])==1
                  and info["projection_rows"][0] in rec["eligible_rows"],"actual projection")
        else:
            check(not info and not ep["plugin_env"] and not ep["plugin_hashes"],"A")
        out[arm]=dict(sha256=digest(stamp),owner=parent.name,exit=0,cache_tokens=cap,
                      tokens=rec["tokens"],correct=rec["correct"],direct=info.get("direct_calls"),
                      checked_exact=summarize(initial,data)["exact"])
    estimate=[]
    matched=0
    for f in frames:
        p=oldroot/("batch-%05d"%f["first"])/"REQUEST.json"
        pred=forecast(read(p)["prompt"])
        estimate.append({"prefill":pred})
        matched+=int(pred==[list(x) for x in f["prefill"]])
    return dict(profile=profile,cohort=trial,who=who,arms=out,frame_matches_to_estimate=matched,
                sha_identical_ids_and_grades=grade,original_owner=old["owner"],original_correct=old["correct"],
                previous_correct=prior["correct"],historical_loss=lost,vs_original=summarize(base,initial),
                new_vs_original_losses=rec["original"]["lost"],last_lost=rec["original"]["last_lost"],
                selected=dict(ordinal=trial_id,first=first_diff(base[trial_id][0],initial[trial_id][0]),
                              lengths=[len(m[trial_id][0]) for m in (base,initial)]),
                estimate=ingress281.shape(estimate),eligible=ingress281.shape(frames),
                proof=info,formal=False,lossless=False,free=False,wheel=rec["wheel"])


if __name__=="__main__":
    print(json.dumps(compare("fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93",
                             Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),sort_keys=True))
