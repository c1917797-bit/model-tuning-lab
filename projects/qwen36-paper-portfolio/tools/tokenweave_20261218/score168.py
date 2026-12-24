"""Resume S164 scoring with one verified transport setup per interpreter."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import renew164 as r
from renew164 import q,need,pin

CODE="b68cf49939a203cf0f90c377cb241ba7402f17e578cedc6824d6ca3748c1f01c"
FAILED="fe7c9c0278916256658b52ceed8f50219d400b303268a1c89e94239d43de7f8e"
TRANSPORT="15c4e84915d98e676feb59375b69ad97ace310b5f1b80087fb8e0b23da73d0e3"


def record(path,value,recovery):
    if recovery:
        pin(path,TRANSPORT)
        need(q.read(path)==value,"prior transport")
    else:
        q.save(path,value)


def score64(k,i,a,action,rec,folder):
    import serial142 as series
    need(k==64 and action=="score" and q.grade.test is series,"scoring context")
    bundle=r.bound(series.catalog_for(q.D))
    t,data=series.selected(bundle,i)
    need(series.plan(t,data)==rec["plan"],"plan64")
    owner,=r.N.glob(r.tag(k,i,a)+".*")
    _,answers,checks=series.reopen(t,a,owner,data)
    result=dict(arm=a,count=len(checks),tokens=sum(len(y[1]) for y in answers),
                stopped=sum(x["finish_reason"]=="stop" for x in checks),full=False)
    record(folder/(a+".json"),result,i==15 and a=="A")
    def reuse(d):
        need(d==q.D and t.ctx.scope==r.N,"scope changed")
        return bundle
    with patch.object(series,"catalog_for",reuse):
        return q.grade.collect(q.D,folder,i,a,owner)


def guard(key):
    need(HERE.parent==r.N and HERE.name.startswith("tw168-restore."),"location")
    q.checked(HERE,key)
    q.checked(r.N,CODE)
    pin(r.N/"identity.json","d60d9b6c74104728ede7830fecd6e8671faa29899842d48539f725ea75bd0ff6")
    pin(r.N/"failure.json",FAILED)
    pin(r.N/"queue.log","96e10bbf5dc1c633bbb22180b012d212cba163c67a4c3507937166dde40f7482")
    need(not q.alive(2584199,715362786),"previous owner live")


if __name__=="__main__":
    os.umask(0o077)
    key,i,a=sys.argv[1:]
    guard(key)
    i=int(i)
    rec=r.check(CODE,64)[i]
    folder=r.N/"64"/f"part-{i:03d}"
    need(rec["index"]==i and rec["plan"]["spec"]["task"]=="MMLU"
         and q.read(folder/"plan.json")==rec,"plan")
    result=score64(64,i,a,"score",rec,folder)
    need(result["owner"].startswith(r.tag(64,i,a)+".") and
         len(result["scored"])==rec["plan"]["spec"]["count"],"score")
    tokens=q.read(folder/(a+".json"))["tokens"]
    need(tokens==sum(x["length"] for x in result["scored"]),"token sum")
    path=folder/(a+".score.json")
    if i==15 and a=="A" and path.exists():
        need(q.read(path)==result,"unconfirmed score")
    else:
        q.save(path,result)
    q.log("scored",owner=result["owner"],tokens=tokens,correct=result["correct"])
