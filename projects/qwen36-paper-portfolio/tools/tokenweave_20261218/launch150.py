"""Run one pair through MAIN. Yield to every live owner and keep S142 untouched."""
import json
import os
import re
import sys
import time
from pathlib import Path
from hashlib import sha256
import subprocess as sp
import queue142 as q
from smoke57 import need, pin, SCORED, FROZEN
from smoke150 import S26, WHEEL

BASE=q.HERE
D=BASE.parent
R=D.parent
Y=D/"tw142-queue.utN3uESI"
CONFIG=R/"YYP_LEASE_CONFIG.json"
PREVIOUS="6d0f15b785a5ad8f209ae2ede0b087a5593ec4f3ca7d195583a138c3cc50b1a1"
PLAN="1e3e547547205d76badb4c56c35c34fd5cd9456342429a88673540314c1abfc3"


def pair(a,b):
    need(a["owner"].startswith("tw150-q1a.") and b["owner"].startswith("tw150-q1b.")
         and a["arm"]=="A" and b["arm"]=="B" and a["hits"] is None
         and len(set(b["hits"]["pids"]))==4, "deployment")
    for x in (a,b):
        need(x["requests"]==len(x["digests"])==32 and x["wave"]==FROZEN and
             [v["ordinal"] for v in x["scored"]]==[0,1,1319,1320,1483,1484] and
             [v["task"] for v in x["scored"]]==[k for k in SCORED for _ in range(2)] and
             all(type(v["correct"]) is bool and v["finish"] in ("stop","length")
                 for v in x["scored"]), "frozen comparison")
    out={}
    for task in SCORED:
        cases=[(u,v) for u,v in zip(a["scored"],b["scored"],strict=True) if u["task"]==task]
        p,r=[sum(x[j]["correct"] for x in cases) for j in (0,1)]
        out[task]=dict(correct=[p,r],count=len(cases),loss_pp=50*(p-r),
            relative_loss_pct=100*(p-r)/p if p else None,
            right_to_wrong=[u["ordinal"] for u,v in cases if u["correct"] and not v["correct"]],
            wrong_to_right=[u["ordinal"] for u,v in cases if v["correct"] and not u["correct"]],
            missing=[sum(x[j]["missing"] for x in cases) for j in (0,1)],
            identical=sum(u["digest"]==v["digest"] for u,v in cases))
    return dict(tasks=out,peak=32,wheel=WHEEL,performance=S26,
                identical=sum(i==j for i,j in zip(a["digests"],b["digests"],strict=True)),
                all_tasks_preserved=all(not v["right_to_wrong"] for v in out.values()),
                formal=False,lossless=False,full=False,smoke_only=True)


def previous_release():
    # A previous service or a pending release is never treated as a free slot.
    if (R/".main-state/tp4.json").exists():
        return None
    if (Y/"failure.json").exists():
        raise ValueError("S142 failure needs inspection")
    events=[json.loads(line) for line in (Y/"queue.log").read_text().splitlines()
            if line.startswith('{"') and line.endswith("}")]
    if not events or events[-1]["event"]!="waiting":
        return None
    earliest=events[-1]["earliest"]
    need(events[-1]["tag"].startswith("tw142-s"),"peer queue")
    return earliest


def run(stage,pin_code,end):
    arm=stage[-1].upper()
    need(stage in ("tw150-q1a","tw150-q1b"), "tag")
    entry=[q.PREFIX,"-B",str(BASE/"smoke150.py")]
    q.verify(BASE,pin_code)
    q.checked(Y,PREVIOUS)
    need(pin(BASE/"plan.json",PLAN)==sp.check_output(entry+["plan",str(D)],timeout=120),"plan drift")
    earliest=time.time()+(q.HANDOFF if arm=="B" else 0)
    q.log("waiting",tag=stage)
    while True:
        need(min(end-time.monotonic(),q.left())>2340*(2 if arm=="A" else 1),"budget")
        need(not list(R.glob(stage+".*")),"existing owner")
        when=previous_release()
        if when is None or time.time()<max(when,earliest):
            time.sleep(3 if when is None else min(5,max(0.1,max(when,earliest)-time.time())))
            continue
        status=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",status))!=list("2345"):
            time.sleep(5)
            continue
        if previous_release()!=when:
            continue
        q.verify(BASE,pin_code)
        q.log("request",tag=stage)
        cmd=["python3","-B",str(q.ADMIT),"--config",str(CONFIG),"--wait-seconds","90",
             "tp4",stage,"--","timeout","-k","95s","1410s",*entry,"run",str(D),arm]
        with (BASE/(arm+".log")).open("a") as sink:
            proc=sp.run(cmd,stdout=sink,stderr=sp.STDOUT)
        candidates=list(R.glob(stage+".*"))
        if proc.returncode==75 and not candidates:
            time.sleep(10)
            continue
        need(proc.returncode==0 and len(candidates)==1,"MAIN terminal")
        break
    owner=candidates[0]
    need(owner.resolve()==owner and q.read(owner/"exit_code")==0,"owner cleanup")
    q.log("released",owner=owner.name)
    sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
    with (BASE/(owner.name+".evidence")).open("x") as f:
        for path in sorted(owner.rglob("*")):
            need(not path.is_symlink(),"owner file")
            if path.is_file():
                name=str(path.relative_to(owner))
                need("\n" not in name and chr(92) not in name,"manifest")
                f.write(sha256(path.read_bytes()).hexdigest()+"  ./"+name+"\n")
    q.verify(BASE,pin_code)
    scored=q.call([*entry,"audit",D,arm,owner],timeout=440)
    q.save(BASE/(arm+".json"),scored)
    q.log("scored",owner=owner.name,cases=len(scored["scored"]))
    return scored


if __name__=="__main__":
    os.umask(0o077)
    need(BASE.name.startswith("tw150-q32.") and BASE==Path.cwd() and
         D.name=="hypic-c16-v030.ij5eJbRr","scope")
    arg,=sys.argv[1:]
    q.verify(BASE,arg)
    pid=os.getpid()
    ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
    q.save(BASE/"identity.json",dict(pid=pid,ticks=ticks,launch=arg))
    try:
        until=time.monotonic()+min(14400,q.left())
        a=run("tw150-q1a",arg,until)
        b=run("tw150-q1b",arg,until)
        compare=pair(a,b)
        q.save(BASE/"compare.json",compare)
        q.log("compared",result=compare)
    except BaseException as e:
        q.save(BASE/"failure.json",dict(error=type(e).__name__,utc=time.time()))
        raise
    q.save(BASE/"terminal.json",dict(utc=time.time(),reason="smoke-paired"))
