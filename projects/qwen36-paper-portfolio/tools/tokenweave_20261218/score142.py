"""Read back both sides independently. HumanEval runs only through the qualified S57 isolated grader."""
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys
import serial142 as test
import gzip
import re
import smoke57 as s
from smoke57 import need, pin

CATALOG = "72f60740b1e1442003874e95549b5755c1ef264fac9532337962426cd120cca7"


def decoder(d):
    """In the installed image. No service is launched and no device is used."""
    from transformers import AutoTokenizer
    f,w,_=s.waves(d)
    m=f.json_file(f.READY)
    for it in f.json_file(f.check(m["tokenizer_compatibility"]))["release"]["target_assets"].values():
        f.check({k:v for k,v in it.items() if k!="raw_path"})
    tok=AutoTokenizer.from_pretrained(m["model_path"],local_files_only=True,trust_remote_code=False)
    rows=json.load(sys.stdin)
    need(1<=len(rows)<=128 and all(0<len(x)<=2048 for x in rows),"decoder scope")
    decoded=[w.planner.S.D.decode(tok,ids) for ids in rows]
    print(json.dumps(decoded,allow_nan=False))


def he_suite(d, o, f):
    import score57 as previous
    pin(Path(previous.__file__), "20ff261b678e30649b496eeb7b8f8b622d50b307173c815f7e18b2ac8934adb5")
    timed, capsule, suite = previous.scorer(d)
    source = o.check(f["source_protocols"]["human_eval_official_data"])
    bundle = {row["task_id"]: row for row in map(json.loads,gzip.decompress(source.read_bytes()).splitlines())}
    need(suite == bundle and len(suite) == 164, "HumanEval suite")
    return timed, capsule, suite


def worker_check(d, owner):
    # Independent process because the original runner imports same-named helpers.
    tools=d/"tw53-timing.IG1UuPCn"
    work=d/"tw38-oracle.PYEzbwtI"
    pin(tools/"measure41.py","89833f4aabef968254a40184af6ac5fbf5ee6f059fc3df417d2f92397e9fa682")
    pin(work/"proof38.py","82a667c244ccdb4c5e8266ba707790cb3e5f2f6ccd1ce3ba98e9463f87ed1983")
    sys.path[:0]=[str(tools),str(work),str(d/"tw22paper")]
    import measure41 as reader
    root=owner/"candidate"
    log="\n".join((root/("server."+k)).read_text(errors="replace") for k in ("stdout","stderr"))
    pids=[json.loads((root/"q38_resident38"/f"rank-{i}.json").read_bytes())["pid"] for i in range(4)]
    ranks=reader.resident(owner,pids)
    matches=[bool(re.search(r"Worker_TP%d pid=%d\b" % (i,p),log)) for i,p in enumerate(pids)]
    return dict(resident=sum(x["exact_roundtrips"] for x in ranks), pids=pids,
                visible_in_log=matches, mixed_claim=False)


def collect(d, folder, index, arm, owner):
    need(1 <= index < 123 and arm in s.ROLES, "identity")
    t, data = test.selected(test.catalog_for(d),index)
    o, rb, w, f, cat, spec, items, i = data
    record = read_catalog(folder.parent)[i]
    need(test.plan(t,data)==record["plan"] and owner.name.startswith(tag(i,arm)+".")
         and folder.name==f"part-{i:03d}", "mismatched index")
    t.q.audit.check_list(owner, folder/(owner.name+".evidence"), full=True)
    plan, answers, checks = test.reopen(t, arm, owner, data)
    previous = json.loads((folder/(arm+".json")).read_bytes())
    count=spec["count"]
    task=spec["task"]
    need(previous == dict(arm=arm, count=count, tokens=sum(len(i[1]) for i in answers),
                         stopped=sum(x["finish_reason"]=="stop" for x in checks),full=False), "transport")
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    proc=subprocess.run([plan["argv"][0],"-B",str(Path(__file__).resolve()),"decode",str(d)],
                        input=json.dumps([y[1] for y in answers]),timeout=180,
                        text=True,stdout=subprocess.PIPE,env=env,check=True)
    decoded=json.loads(proc.stdout.strip().splitlines()[-1])
    need(len(decoded)==count and all(y[2]==value for y,value in zip(answers,decoded)), "local decoder")
    gold=rb.gold_sources(f)
    post=w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"], "scorer identity")
    if task=="HumanEval":
        timed,capsule,suite=he_suite(d,o,f)
    proof = None
    if arm=="B":
        proc=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"workers",str(d),str(owner)],
                            text=True,stdout=subprocess.PIPE,timeout=90,check=True)
        proof=json.loads(proc.stdout)
        need(proof["resident"]==692, "resident checks")
    results=[]
    for (row,ids,txt),check in zip(answers,checks,strict=True):
        outcome = None
        if task=="HumanEval":
            case=suite[row["id"]]
            completion=post.human_eval_completion(txt,case["prompt"])["completion"]
            outcome=timed.evaluate(capsule,timed.compose(case,completion))["outcome"]
            need(outcome in ("passed","failed","timed_out"), "inconclusive protected test")
            grade={"correct": outcome=="passed"}
        else:
            grade=rb.grade(row,txt,gold,post)
        need(type(grade["correct"]) is bool and row["task"]==task and row["id"]==check["id"],
             "scored case")
        results.append(dict(ordinal=row["ordinal"],correct=grade["correct"],length=len(ids),
                            protected=outcome,finish=check["finish_reason"],ids=sha256(w.C.canonical(ids)).hexdigest()))
    return dict(owner=owner.name,arm=arm,spec=spec,entry=o.ref(owner/s.ROLES[arm]/"ENTRY_PLAN.json")["sha256"],
                index=i,task=task,proof=proof,full=False,scored=results,correct=sum(r["correct"] for r in results))



def tag(i,arm):
    return "tw142-s%03d%s" % (i,arm.lower())


def read_catalog(home):
    records=json.loads(pin(home/"catalog.json",CATALOG))["records"]
    need(len(records)==123 and [r["index"] for r in records]==list(range(123)), "catalog")
    return records


def compare(a,b,i,spec):
    start=spec["first_ordinal"]
    n=spec["count"]
    need(a["arm"]=="A" and b["arm"]=="B" and a["spec"]==b["spec"]==spec and
         a["task"]==b["task"]==spec["task"] and not a["full"] and not b["full"], "pair")
    if i:
        need(a["index"]==b["index"]==i and a["proof"] is None and b["proof"]["resident"]==692,
             "coverage")
    for x in (a,b):
        score=x["scored"]
        need([r["ordinal"] for r in score]==list(range(start,start+n)) and
             all(type(r["correct"]) is bool for r in score) and x["correct"]==sum(r["correct"] for r in score),
             "complete ordinals")
    pairs=list(zip(a["scored"],b["scored"],strict=True))
    lost=[x["ordinal"] for x,y in pairs if x["correct"] and not y["correct"]]
    won=[x["ordinal"] for x,y in pairs if y["correct"] and not x["correct"]]
    p,q=a["correct"],b["correct"]
    return dict(task=spec["task"],shard=i,count=n,correct=[p,q],loss_pp=100*(p-q)/n,
                relative_loss_pct=100*(p-q)/p if p else None,right_to_wrong=lost,wrong_to_right=won,
                identical=sum(x["ids"]==y["ids"] for x,y in pairs),non_regression=not lost and q>=p,
                full=False,formal=False,lossless=False,concurrency=1,mixed_path_verified=False)


if __name__=="__main__":
    action=sys.argv[1]
    d=Path(sys.argv[2]).resolve(strict=True)
    if action=="decode":
        decoder(d)
    else:
        if action=="workers":
            out=worker_check(d,Path(sys.argv[3]))
        else:
            need(action=="collect" and len(sys.argv)==7, "command")
            out=collect(d,Path(sys.argv[3]),int(sys.argv[4]),sys.argv[5],Path(sys.argv[6]))
        print(json.dumps(out,sort_keys=True,allow_nan=False))
