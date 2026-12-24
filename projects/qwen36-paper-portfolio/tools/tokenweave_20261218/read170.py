"""Re-read one complete MMLU deployment pair without starting a service.

Use the frozen home as cwd and pass the pinned job directory. Each call uses
a fresh interpreter because the two vLLM transport setups are stateful.
"""
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

KEY="f5119c2e00effd72290382d79f03605ec21cd53822fd4e7c42307c2df30fb554"
JOB="tw170-batch.8gufva77"


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(p,owners):
    allowed={"A.log","B.log","plan.json","A.score.json","B.score.json","compare.json"}
    for owner in owners:
        require(owner==Path(owner).name and "/" not in owner and chr(92) not in owner,"owner")
        allowed.add(owner+".evidence")
    listing=p/"results.sha256"
    require(listing.is_file() and not listing.is_symlink() and len(allowed)==8,"receipt")
    require({f.name for f in p.iterdir()}==allowed|{listing.name},"stage files")
    for line in listing.read_text().splitlines():
        sha,name=line.split("  ",1)
        require(name in allowed and not (p/name).is_symlink() and digest(p/name)==sha,"stage hash")
        allowed.remove(name)
    require(not allowed,"missing receipt")
    return digest(listing)


def timing(owner,root,tags,lower,upper):
    start,end=[datetime.fromisoformat((owner/name).read_text().strip()) for name in
               ("started_target_clock","ended_target_clock")]
    require(lower<=start<end<=upper,"window")
    waves=[]
    for name in tags:
        wire=json.loads((root/name/"HTTP.json").read_bytes())
        waves.append((wire["end"]-wire["begin"])/1e9)
    wall=(end-start).total_seconds()
    require(min(waves)>0 and sum(waves)<wall,"duration")
    return dict(owner=owner.name,start=start.isoformat(),end=end.isoformat(),
                owner_s=wall,waves_s=waves,non_wave_s=wall-sum(waves))


def audit(base,k,i):
    require(base.resolve(strict=True)==base and base.name==JOB and
            digest(base/"launch.sha256")==KEY,"job")
    sys.path.insert(0,str(base))
    import queue170 as ctl
    b,q,r=ctl.batch,ctl.q,ctl.r
    b.guard(KEY)
    require(base==b.BASE and Path.cwd()==r.HOME[k],"home")
    p=ctl.folder(k,i)
    require(p.resolve(strict=True)==p,"folder")
    arms=[q.read(p/(a+".score.json")) for a in "AB"]
    receipt=manifest(p,[x["owner"] for x in arms])
    clocks=[]
    with ExitStack() as stack:
        t,data=b.setup(stack,k,i)
        plan=b.preview(t,data)
        require(plan==q.read(p/"plan.json"),"plan")
        names=[name for name,_,_ in b.groups(data)]
        for a,x in zip("AB",arms,strict=True):
            owner,=r.N.glob(b.tag(k,i,a)+".*")
            require(owner.name==x["owner"] and q.read(owner/"exit_code")==0,"owner")
            t.q.audit.check_list(owner,p/(owner.name+".evidence"),full=True)
            require(b.audit(t,data,k,a,owner)==x,"score")
            clocks.append(timing(owner,owner/b.ROLES[a],names,
                                 datetime.fromisoformat(r.START),datetime.fromisoformat(r.STOP)))
    require(datetime.fromisoformat(clocks[0]["end"])<=datetime.fromisoformat(clocks[1]["start"]),"arm overlap")
    c=ctl.compare(*arms)
    require(c==q.read(p/"compare.json") and digest(p/"results.sha256")==receipt,"comparison")
    return dict(receipt=receipt,clock=clocks,packet_hash=hashlib.sha256(
        json.dumps(plan["packets"]).encode()).hexdigest(),**c)


if __name__=="__main__":
    base,k,i=sys.argv[1:]
    print(json.dumps(audit(Path(base),int(k),int(i)),sort_keys=True,allow_nan=False))
