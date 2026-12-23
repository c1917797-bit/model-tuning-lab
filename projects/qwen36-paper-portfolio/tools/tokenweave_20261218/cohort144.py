"""On yyp, audit the first N *closed* pairs. Do not execute generated code."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import score142 as grade
import serial142 as series
import full141 as first
from smoke57 import need, pin, ROLES
from risk138 import PAT

QUEUE = "tw142-queue.utN3uESI"
LAUNCH = "6d0f15b785a5ad8f209ae2ede0b087a5593ec4f3ca7d195583a138c3cc50b1a1"
TASKS = {"GSM8K":1319,"HumanEval":164,"MMLU":14042}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def tally(rows, total):
    """Report unrounded case counts and the two different quality rules."""
    n=len(rows)
    need(0<n<=total, "count")
    p=sum(x["correct"] for x,y in rows)
    q=sum(y["correct"] for x,y in rows)
    lost=[x["ordinal"] for x,y in rows if x["correct"] and not y["correct"]]
    won=[x["ordinal"] for x,y in rows if y["correct"] and not x["correct"]]
    diff=[x["ordinal"] for x,y in rows if x["ids"]!=y["ids"]]
    same=[x["ordinal"] for x,y in rows if x["ids"]==y["ids"] and x["correct"]!=y["correct"]]
    truncated=[[r[j]["ordinal"] for r in rows if r[j]["finish"]=="length"] for j in (0,1)]
    timeout=[[r[j]["ordinal"] for r in rows if r[j].get("protected")=="timed_out"] for j in (0,1)]
    return dict(paired=n,total=total,complete=n==total,correct=[p,q],accuracy_pct=[100*p/n,100*q/n],
                loss_pp=100*(p-q)/n,relative_loss_pct=100*(p-q)/p if p else None,
                within_one_pp=100*(p-q)<=n,within_one_percent_relative=100*(p-q)<=p if p else None,
                right_to_wrong=lost,wrong_to_right=won,identical=n-len(diff),different=diff,
                same_ids_grade_changes=same,truncated=truncated,execution_timeout=timeout,
                output_tokens=[sum(r[j]["length"] for r in rows) for j in (0,1)],
                observed_non_regression=not lost and q>=p)


def aggregate(records, pairs, targets=TASKS):
    groups={task:[] for task in targets}
    cursor=0
    owners=set()
    need(0<len(pairs)<=len(records),"missing or repeated pair")
    for i,(a,b,report) in enumerate(pairs):
        spec=records[i]["plan"]["spec"]
        need(records[i]["index"]==i and spec["first_ordinal"]==cursor and
             grade.compare(a,b,i,spec)==report, "catalog or comparison mismatch")
        for arm in (a,b):
            need(arm["owner"] not in owners,"reused execution")
            owners.add(arm["owner"])
        for x,y in zip(a["scored"],b["scored"],strict=True):
            need(x["ordinal"]==y["ordinal"]==cursor, "non-contiguous case")
            for r in (x,y):
                need(type(r["correct"]) is bool and type(r["length"]) is int and
                     0<r["length"]<=2048 and r["finish"] in ("stop","length")
                     and isinstance(r["ids"],str) and len(r["ids"])==64,"scored case")
                if spec["task"]=="HumanEval":
                    need(r["protected"] in ("passed","failed","timed_out") and
                         r["correct"]==(r["protected"]=="passed"), "protected grade")
            groups[spec["task"]].append((x,y))
            cursor+=1
    stats={task:tally(group,targets[task]) for task,group in groups.items() if group}
    return dict(paired_shards=len(pairs),paired_cases=cursor,total=sum(targets.values()),
                remaining=sum(targets.values())-cursor,by_task=stats,
                all_cases_read=cursor==sum(targets.values()) and len(pairs)==len(records),
                mixed_path_verified=False,formal=False,lossless=False)


def verify_files(folder, expected=None):
    sums=folder/"results.sha256"
    if expected:
        pin(sums,expected)
    names=[]
    for line in sums.read_text().splitlines():
        value,name=line.split("  ",1)
        need(name not in ("",".","..") and Path(name).name==name and "/" not in name
             and chr(92) not in name, "manifest escape")
        pin(folder/name,value)
        names.append(name)
    required={"A.json","B.json","compare.json"}
    if not expected:
        required.update(("A.score.json","B.score.json","plan.json"))
    need(len(names)==len(set(names)) and required<=set(names), "missing artifacts")
    return digest(sums)


def geometry(root):
    log=(root/"server.stdout").read_text(errors="replace")
    rows=[tuple(map(int,m)) for m in PAT.findall(log)]
    need(rows and len(rows)==log.count("Iteration(") and
         all(r[0]==j for j,r in enumerate(rows)), "iteration continuity")
    need(all(p+d==1 and p in (0,1) and bool(p)==bool(c) and d<=g<=2*d
             for _,p,c,d,g in rows), "unexpected parallel request")
    return dict(steps_including_barrier=len(rows),mixed=0,
                generation_rows_including_barrier=sum(r[-1] for r in rows))


def classify(diagnostics, arm, task, gr, parsed=None, invalid=None):
    """Classify a frozen decision. Never rescore from a later line or skip a case."""
    if task=="HumanEval":
        kind=gr["protected"]
        need(kind in ("passed","failed","timed_out") and (kind=="passed") is gr["correct"],
             "protected grade")
    else:
        need(task in ("MMLU","GSM8K") and parsed["correct"] is gr["correct"], "gold mismatch")
        if task=="MMLU":
            missing=parsed["prediction"] is None
        else:
            need(invalid is not None, "missing original GSM invalid sentinel")
            missing=parsed["answer"]==invalid
        need(not (missing and gr["correct"]), "unparsed hit")
        kind="unparsed" if missing else ("correct" if gr["correct"] else "parsed_wrong")
    buckets=diagnostics.setdefault(task,{}).setdefault(arm,{})
    stats=buckets.setdefault(kind,{"count":0,"truncated":0})
    stats["count"]+=1
    stats["truncated"]+=int(gr["finish"]=="length")


def verify_arm(d,y,folder,i,arm,bundle,record,diagnostics=None):
    # setup() adapts the original input transport once per interpreter.
    t,data=series.selected(bundle,i)
    if i==0:
        data=data[:-1]
        engine=first
        stage=d/"tw141-gsm.YlcM0f9R"
        scored=read(folder/(arm+".json"))
        tag="tw141-q1"+arm.lower()
    else:
        engine=series
        need(series.plan(t,data)==record["plan"],"plan binding")
        stage=folder
        scored=read(folder/(arm+".score.json"))
        tag=grade.tag(i,arm)
    o,rb,w,f,cat,spec,items=data[:7]
    owner,=d.parent.glob(tag+".*")
    need(owner.name==scored["owner"] and spec==record["plan"]["spec"],"wrong shard")
    root=owner/ROLES[arm]
    t.q.audit.check_list(owner,stage/(owner.name+".evidence"),full=True)
    plan,answers,checks=engine.reopen(t,arm,owner,data)
    need(digest(root/"ENTRY_PLAN.json")==scored["entry"] and
         plan["spec"]==spec and plan["concurrency"]==1, "entry")
    if arm=="B":
        proof=json.loads(subprocess.check_output([sys.executable,"-B",str(y/"score142.py"),
                         "workers",str(d),str(owner)],cwd=y,timeout=100))
        need(proof==(scored["proof"] if i else read(y/"first.json")["proof"])
             and proof["resident"]==692 and len(proof["pids"])==4, "resident")
    post=w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"], "postprocess")
    gold=rb.gold_sources(f)
    invalid=post.gsm_module().INVALID_ANS if diagnostics is not None and spec["task"]=="GSM8K" else None
    for (row,ids,txt),check,gr in zip(answers,checks,scored["scored"],strict=True):
        need(row["ordinal"]==gr["ordinal"] and check["finish_reason"]==gr["finish"]
             and len(ids)==check["tokens"]==gr["length"] and
             hashlib.sha256(w.C.canonical(ids)).hexdigest()==gr["ids"], "token receipt")
        parsed=None
        if row["task"]!="HumanEval":
            parsed=rb.grade(row,txt,gold,post)
            need(parsed["correct"]==gr["correct"], "gold mismatch")
        else:
            need(gr["protected"] in ("passed","timed_out","failed"),
                 "original protected scorer receipt required")
        if diagnostics is not None:
            classify(diagnostics,arm,row["task"],gr,parsed,invalid)
    geometry_summary=geometry(root)
    return scored,dict(owner=owner.name,entry=scored["entry"],inventory=digest(owner/"SHA256SUMS"),
                       evidence=digest(stage/(owner.name+".evidence")),**geometry_summary)


def audit(d,count,diagnose=False):
    diagnostics={} if diagnose else None
    y=d/QUEUE
    pin(y/"launch.sha256",LAUNCH)
    subprocess.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=y,check=True)
    for name in ("full141.py","score142.py","serial142.py","smoke57.py"):
        need(digest(Path(__file__).parent/name)==digest(y/name), "runner drift")
    records=grade.read_catalog(y)
    need(1<=count<=len(records),"prefix")
    bundle=series.catalog_for(d)
    pairs=[]
    inventory=[]
    for i in range(count):
        folder=y/f"part-{i:03d}" if i else d/"tw141-score.rfc2A5aT/grades"
        listing=verify_files(folder,None if i else
                      "116c59b3539b93cd85110a90cf9859c85de1f4dcb81130d3aa0a9e4a7e122b06")
        if i:
            need(read(folder/"plan.json")==records[i],"plan")
        else:
            need(read(y/"first.json")["receipt"]==listing and
                 read(y/"first.json")["comparison"]==read(folder/"compare.json"),"first")
        pair=[]
        meta=dict(index=i,receipt=listing)
        for arm in ("A","B"):
            scored,ref=verify_arm(d,y,folder,i,arm,bundle,records[i],diagnostics)
            pair.append(scored)
            meta[arm]=ref
        pairs.append((*pair,read(folder/"compare.json")))
        inventory.append(meta)
    result=dict(aggregate(records,pairs),inventory=inventory,humaneval_reexecuted=False)
    if diagnose:
        for task,summary in result["by_task"].items():
            for j,arm in enumerate(("A","B")):
                buckets=diagnostics[task][arm]
                need(sum(v["count"] for v in buckets.values())==summary["paired"] and
                     sum(v["truncated"] for v in buckets.values())==len(summary["truncated"][j]) and
                     sum(v["count"] for k,v in buckets.items() if k in ("passed","correct"))
                     ==summary["correct"][j], "inconsistent diagnostics")
        result["breakdown"]=diagnostics
    return result


if __name__=="__main__":
    need(sys.argv[3:] in ([],["--diagnose"]), "optional flag --diagnose")
    print(json.dumps(audit(Path(sys.argv[1]).resolve(strict=True),int(sys.argv[2]),len(sys.argv)==4),
                     sort_keys=True,allow_nan=False))
