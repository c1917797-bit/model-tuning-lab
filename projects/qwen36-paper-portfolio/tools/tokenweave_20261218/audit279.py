"""Independent wire check. Counted answers and retirement are deliberately separate."""
import json
from pathlib import Path
import re
import sys
import arrival277
from cross213 import rows, diff, source, check, digest, read, first_diff
from trace271 import possible


def order(log,root,sizes):
    expected=[]
    dirs=sorted(root.glob("batch-*"))+[root/"retirement-barrier"]
    for folder,n in zip(dirs,sizes,strict=True):
        rid=read(folder/"HTTP.json")["rid"]
        expected.append("PAUSED_ALL")
        expected.extend(("cmpl-"+rid+"-"+str(i)) for i in range(n))
        expected.append("UNPAUSED")
    seen=[]
    for line in log.splitlines():
        if "setting pause state to " in line:
            seen.append(line.split("setting pause state to ")[1].strip())
        elif "Added request " in line:
            m=re.search(r"Added request (\S+)-[0-9a-f]{8}\.",line)
            check(m is not None,"ADD identity")
            seen.append(m[1])
    check(seen==expected,"engine pause and submission order")


def changes(base,test,selected):
    flip=diff(base,test)
    return dict(exact=len(base)-len(flip),different=sorted(flip),
                examples=[dict(ordinal=j,first=first_diff(base[j][0],test[j][0]) if j in flip else None,
                               lengths=[len(x[j][0]) for x in (base,test)],
                               finish=[x[j][1] for x in (base,test)]) for j in selected])


def audit(folder,k):
    idx=122 if k==32 else 116
    target=[15468,15478] if k==32 else [14719,14735]
    width=[32,32,26] if k==32 else [32]*12
    prefix="tw277" if k==32 else "tw278"
    home=folder.parent
    ident=read(folder/"identity.json")
    check(ident==read(home/(prefix+"-claim.json")) and ident["folder"]==folder.name
          and digest(folder/"launch.sha256")==ident["launch"],"experiment identity")
    part=source(home,idx)/str(k)/f"part-{idx:03d}"
    old=read(part/"A.score.json")
    orig=home/old["owner"]/"native"
    old_steps,baseline=rows(orig)
    out={}
    base=None
    terminal=read(folder/"terminal.json")
    check(terminal["last"] in ("A2","B1") and terminal["formal"] is False
          and not (folder/"failure.json").exists(),"closure")
    arms=("A1","A2","B1") if terminal["last"]=="B1" else ("A1","A2")
    for arm in arms:
        entry=folder/(arm+".json")
        rec=read(entry)
        parent=home/rec["owner"]
        root=parent/("candidate" if arm=="B1" else "native")
        check(rec["arm"]==arm and rec["count"]==sum(width) and rec["launch"]==ident["launch"]
              and rec["reference"]==digest(part/"results.sha256") and read(parent/"exit_code")==0
              and digest(root/"ENTRY_PLAN.json")==rec["entry"],"binding")
        check(arrival277.review(root)==rec["admission"] and rec["admission"]["prompts"]==width+[1],"admission")
        log=(root/"server.stdout").read_text(errors="replace")
        order(log,root,width+[1])
        cap,={int(n.replace(",","")) for n in re.findall(r"NPU KV cache size:\s+([0-9,]+) tokens",log)}
        steps,data=rows(root)
        check([f["request"] for f in old_steps]==[f["request"] for f in steps]
              and len(data)==sum(width) and sum(len(x[0]) for x in data.values())==rec["tokens"],"coverage")
        check(sorted(diff(baseline,data))==rec["original"]["changed"],"reference comparison")
        if base is None:
            base=data
            frames=steps
        else:
            check(sorted(diff(base,data))==rec["first"]["changed"] and
                  (frames==steps)==rec["first"]["geometry"],"comparison")
        out[arm]=dict(sha256=digest(entry),cache_tokens=cap,
                      eligible_mixed=[s for f in steps for s in f["prefill"] if possible(s)],
                      all_steps_equal=steps==frames,exact=len(data)-len(diff(base,data)),
                      owner=parent.name,code=read(parent/"exit_code"),
                      scores_and_ids=rec["ids_and_grades"],tokens=rec["tokens"],
                      correct=rec["correct"],original_losses=rec["original"]["lost"])
    matched=all(x["all_steps_equal"] and x["exact"]==sum(width) and
                x["scores_and_ids"]==out["A1"]["scores_and_ids"] for x in out.values())
    check(terminal["matched"]==matched,"terminal vs recheck")
    report=dict(arms=out,terminal=terminal,launch=ident["launch"],original=old["owner"],
                correct=old["correct"],compared_with_A1=changes(baseline,base,target),
                prefill=[s["prefill"] for s in frames],gaps=[s["gap"] for s in frames],
                historical_protocol=False,formal=False,lossless=False)
    if "B1" in arms:
        candidate=read(folder/"B1.json")
        report.update(proof=candidate["audit_proof"],wheel=candidate["wheel"])
    return report


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,sort_keys=True))
