"""Independent same-profile native repeat of part 071. No replacement scores."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
JOB=HERE.parent/"tw180-release.PXYluumt"
sys.path.insert(0,str(JOB))
import release180 as source
from release180 import batch,r,q,need,series

RELEASE="be93f09511ec13fb6ae869d53d8f2a46f55dc02768030a856c37fcbbbd34adea"
PAIR="3bb1b488c1a58faf9a05f752aad76108486b4b0e7577be94d7dee1d60d6d7ed3"
D="fcaf748aab398702e814e074c66d89fb5f36382a0a0b35029461c92df95850d6"
TOOLS=q.R.parent.parent/"model-tuning-lab"/"projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
TIME=1040


def geometry(root):
    code="from align192 import geometry; from pathlib import Path; import sys,json; print(json.dumps(geometry(Path(sys.argv[1]))))"
    return json.loads(sp.check_output([q.PREFIX,"-B","-c",code,str(root)],cwd=TOOLS,timeout=60))


def seal(owner):
    with (owner/"repeat.sha256").open("x") as f:
        for path in sorted((owner/"native").rglob("*")):
            need(not path.is_symlink(),"link")
            if path.is_file():
                f.write(sha256(path.read_bytes()).hexdigest()+"  "+str(path.relative_to(owner))+"\n")


def report(t,data,name,part,key):
    owner,=r.N.glob(name+".*")
    root=owner/"native"
    sp.run(["sha256sum","--quiet","-c","repeat.sha256"],cwd=owner,check=True)
    ref=q.read(part/"A.score.json")
    original=r.N/ref["owner"]/"native"
    current=q.read(root/"ENTRY_PLAN.json")
    first=q.read(original/"ENTRY_PLAN.json")
    argv=first["argv"][:]
    argv[argv.index("--port")+1]=str(current["port"])
    need(current["argv"]==argv and current["base_env_sha"]==first["base_env_sha"] and
         not current["plugin_env"] and not current["plugin_hashes"] and
         all(current[f]==first[f] for f in ("generation","common_window","catalog","concurrency","spec")),"native")
    prev=r.N/"tw196-burst.ZHouOUAY/audit196.json"
    q.pin(prev,D)
    d=q.read(prev)
    trial=r.N/d["owner"]
    q.pin(trial/"candidate.sha256",d["manifest"])
    sp.run(["sha256sum","--quiet","-c","candidate.sha256"],cwd=trial,check=True)
    frames=[geometry(x) for x in (original,trial/"candidate",root)]
    need(all(len(x)==12 for x in frames),"steps")
    packets=[]
    for a,b,c in zip(*frames,strict=True):
        need(a["first"]==b["first"]==c["first"] and a["request"]==b["request"]==c["request"],"inputs")
        packets.append(dict(start=a["first"],step_matches=[a==c,b==c],
                       prefill_counts=[[s[0] for s in f["prefill"]] for f in (a,b,c)]))
    score=batch.audit(t,data,32,"A",owner)
    diffa=[]
    diffd=[]
    prior=[]
    offset=0
    for p in packets:
        folder="batch-%05d"%p["start"]
        choices=q.read(trial/"candidate"/folder/"RESPONSE.json")["choices"]
        need(len(choices)==32,"choices")
        for idx,c in enumerate(choices):
            a=ref["scored"][offset]
            b=score["scored"][offset]
            j=a["ordinal"]
            need(c["index"]==idx and j==b["ordinal"]==p["start"]+idx,"row")
            digest=sha256(data[2].C.canonical(c["token_ids"])).hexdigest()
            if a["ids"]!=digest:
                prior.append(j)
            if a["ids"]!=b["ids"]:
                diffa.append(j)
            if b["ids"]!=digest:
                diffd.append(j)
            offset+=1
    need(prior==d["versus_AB"][0]["different"] and offset==384,"prior result")
    aa=set(diffa)
    ad=set(prior)
    return dict(launch=key,owner=owner.name,manifest=t.q.digest(owner/"repeat.sha256"),entry=score["entry"],
          reference=PAIR,trial=D,profile=32,count=offset,correct=score["correct"],tokens=score["tokens"],
          same_native_changes=diffa,repeat_vs_D=diffd,reproduced=sorted(ad&aa-set(diffd)),
          new_aa=sorted(aa-ad),packets=packets,formal=False,lossless=False)


def main(action,key):
    need(HERE.parent==r.N and HERE.name.startswith("tw197-aa.") and Path.cwd()==r.HOME[32],"scope")
    q.checked(HERE,key)
    source.guard(RELEASE)
    part=JOB/"32/part-071"
    sp.run([q.PREFIX,"-B","pair186.py",str(JOB),"32","71",PAIR],cwd=TOOLS,stdout=sp.DEVNULL,
            timeout=90,check=True)
    name="tw197-aa32-"+HERE.name.split(".")[-1].lower()
    with ExitStack() as stack:
        t,data=batch.setup(stack,32,71)
        plan=batch.preview(t,data)
        frozen=q.read(part/"plan.json")
        need(all(plan[f]==frozen[f] for f in plan if f!="plugins") and frozen["release"]==RELEASE
             and frozen["wheel"]==source.u.WHEEL and plan["spec"]["count"]==384,"plan")
        stack.enter_context(patch.object(batch,"tag",lambda *args:name))
        if action=="run":
            owner=t.h.owner_dir()
            need(owner.parent==r.N and owner.name.startswith(name+".") and r.active()>TIME+320,"MAIN")
            with patch.object(series,"collect",batch.collect),patch.object(series,"seconds",lambda _:TIME):
                series.run(t,"A",data)
            seal(owner)
        elif action=="check":
            print(name,int(r.active()))
        else:
            need(action=="audit","action")
            print(json.dumps(report(t,data,name,part,key),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
