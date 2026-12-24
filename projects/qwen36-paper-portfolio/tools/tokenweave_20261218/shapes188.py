"""Compare prefill and full step geometry using only requests and engine logs."""
import json
from pathlib import Path
import sys
from q64_audit import check, digest, read
from wave183 import PAT, compatible


def geometry(root):
    paths=sorted(root.glob("batch-*"))
    check(paths, "no packets")
    prompts=[read(p/"REQUEST.json")["prompt"] for p in paths]
    barrier=read(root/"retirement-barrier"/"REQUEST.json")["prompt"]
    text=(root/"server.stdout").read_text(errors="replace")
    rows=[tuple(map(int,x)) for x in PAT.findall(text)]
    check(len(rows)==text.count("Iteration("),"iteration coverage")
    groups,gaps=compatible(rows,prompts,sum(map(len,barrier)))
    return [dict(first=int(p.name.split("-")[-1]),request=digest(p/"REQUEST.json"),
                 gap=gap,steps=steps,prefill=[s for s in steps if s[0]])
            for p,steps,gap in zip(paths,groups,gaps,strict=True)]


def compare(references,test):
    check(references and test and all(len(r)==len(test) for r in references),"packets")
    out=[]
    for j,item in enumerate(test):
        peers=[r[j] for r in references]
        check(all((r["first"],r["request"])==(item["first"],item["request"]) for r in peers),"input")
        prefill=[a["prefill"]==item["prefill"] and a["gap"]==item["gap"] for a in peers]
        exact=[a["steps"]==item["steps"] for a in peers]
        if not all(exact) or not all(prefill):
            out.append(dict(first=item["first"],prefill_matches=prefill,all_steps_match=exact,
                            steps=len(item["steps"]),prefill=item["prefill"],context_gap=item["gap"]))
    return dict(packets=len(test),exceptions=out,observed_worker_order=False)


if __name__=="__main__":
    *refs,subject=map(Path,sys.argv[1:])
    report=compare([geometry(r) for r in refs],geometry(subject))
    print(json.dumps(dict(report,references=[r.parent.name for r in refs],subject=subject.parent.name,
                          log=digest(subject/"server.stdout")),sort_keys=True))
