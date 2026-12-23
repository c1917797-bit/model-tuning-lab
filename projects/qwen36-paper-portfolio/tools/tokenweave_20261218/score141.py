"""Read back both sides independently. No inference and no execution of generated code."""
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys
import full141 as test
import smoke57 as s
from smoke57 import need, pin

DIR = "tw141-gsm.YlcM0f9R"
LAUNCH = "f3d09e9dde2fe3808ecbb24f882b071dbe5f8e8ce122a9ad13bc4576f4ad00e9"


def decoder(d):
    """In the installed image. No service is launched and no device is used."""
    from transformers import AutoTokenizer
    f,w,_=s.waves(d)
    m=f.json_file(f.READY)
    for it in f.json_file(f.check(m["tokenizer_compatibility"]))["release"]["target_assets"].values():
        f.check({k:v for k,v in it.items() if k!="raw_path"})
    tok=AutoTokenizer.from_pretrained(m["model_path"],local_files_only=True,trust_remote_code=False)
    rows=json.load(sys.stdin)
    need(len(rows)==128 and all(0<len(x)<=2048 for x in rows),"decoder scope")
    decoded=[w.planner.S.D.decode(tok,ids) for ids in rows]
    print(json.dumps(decoded,allow_nan=False))


def collect(d, arm):
    stage = d/DIR
    listing = pin(stage/"launch.sha256", LAUNCH).decode().splitlines()
    for line in listing:
        h, name = line.split()
        pin(stage/name, h)
        if name.endswith(".py"):
            pin(Path(__file__).parent/name, h)
    t, data = test.selected(d)
    o, rb, w, f, cat, spec, items = data
    owner, = d.parent.glob("tw141-q1"+arm.lower()+".*")
    t.q.audit.check_list(owner, stage/(owner.name+".evidence"), full=True)
    plan, answers, checks = test.reopen(t, arm, owner, data)
    previous = json.loads((stage/(arm+".json")).read_bytes())
    need(previous == dict(arm=arm, count=128, tokens=sum(len(i[1]) for i in answers),
                         stopped=sum(x["finish_reason"]=="stop" for x in checks),full=False), "transport")
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    proc=subprocess.run([plan["argv"][0],"-B",str(Path(__file__).resolve()),"decode",str(d)],
                        input=json.dumps([y[1] for y in answers]),timeout=180,
                        text=True,stdout=subprocess.PIPE,env=env,check=True)
    decoded=json.loads(proc.stdout.strip().splitlines()[-1])
    need(len(decoded)==128 and all(y[2]==value for y,value in zip(answers,decoded)), "local decoder")
    gold=rb.gold_sources(f)
    post=w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"], "scorer identity")
    results=[]
    for (row,ids,txt),check in zip(answers,checks,strict=True):
        grade=rb.grade(row,txt,gold,post)
        need(type(grade["correct"]) is bool and row["task"]=="GSM8K" and row["id"]==check["id"],
             "scored case")
        results.append(dict(ordinal=row["ordinal"],correct=grade["correct"],length=len(ids),
                            finish=check["finish_reason"],ids=sha256(w.C.canonical(ids)).hexdigest()))
    return dict(owner=owner.name,arm=arm,spec=spec,entry=o.ref(owner/s.ROLES[arm]/"ENTRY_PLAN.json")["sha256"],
                task="GSM8K",full=False,scored=results,correct=sum(r["correct"] for r in results))


def compare(a,b):
    need(a["arm"]=="A" and b["arm"]=="B" and a["spec"]==b["spec"] and
         a["task"]==b["task"]=="GSM8K" and not a["full"] and not b["full"], "pair")
    for x in (a,b):
        score=x["scored"]
        need([r["ordinal"] for r in score]==list(range(128)) and
             all(type(r["correct"]) is bool for r in score) and x["correct"]==sum(r["correct"] for r in score),
             "complete ordinals")
    pairs=list(zip(a["scored"],b["scored"],strict=True))
    lost=[x["ordinal"] for x,y in pairs if x["correct"] and not y["correct"]]
    won=[x["ordinal"] for x,y in pairs if y["correct"] and not x["correct"]]
    p,q=a["correct"],b["correct"]
    return dict(task="GSM8K",shard=0,count=128,correct=[p,q],loss_pp=100*(p-q)/128,
                relative_loss_pct=100*(p-q)/p if p else None,right_to_wrong=lost,wrong_to_right=won,
                identical=sum(x["ids"]==y["ids"] for x,y in pairs),non_regression=not lost and q>=p,
                full=False,formal=False,lossless=False,concurrency=1,mixed_path_verified=False)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="decode":
        decoder(Path(sys.argv[2]))
    else:
        if action=="compare":
            out=compare(*(json.loads(Path(p).read_bytes()) for p in sys.argv[2:4]))
        else:
            need(action=="collect" and sys.argv[3] in s.ROLES, "command")
            out=collect(Path(sys.argv[2]).resolve(strict=True),sys.argv[3])
        print(json.dumps(out,sort_keys=True,allow_nan=False))
