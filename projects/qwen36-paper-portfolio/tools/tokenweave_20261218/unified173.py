"""Isolated quality-only verification of the released wheel using the sealed S170 pilot."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import os
import re
import signal
import subprocess as sp
import sys
import time
import zipfile

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"tw170-batch.8gufva77"
sys.path.insert(0,str(BASE))
import batch170 as batch
from batch170 import q,r,need,pin,series

KEY="f5119c2e00effd72290382d79f03605ec21cd53822fd4e7c42307c2df30fb554"
RESULT={32:"76171fdc026b7a0917f46e2993d93d1685cabe863a0439a7ba1aa32aba9ff470",
        64:"ea3c57e11391c95031e00d66a928e7fd6fbdeb660bcad36eceef93e96755fc77"}
WHEEL="044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
DEPLOY=q.D/"tw171-wheel.YYxI0pgH"
SITE=DEPLOY/"site"
BUDGET=1050


def installed():
    wheel=DEPLOY/"q38_weave-0.2.0-py3-none-any.whl"
    pin(wheel,WHEEL)
    need(SITE.resolve(strict=True)==SITE,"site")
    with zipfile.ZipFile(wheel) as z:
        names=[x for x in z.namelist() if x.endswith((".py","entry_points.txt","METADATA"))]
        need(len(names)==len(set(names))==9,"distribution")
        hashes={x:sha256(z.read(x)).hexdigest() for x in names}
    for path in SITE.rglob("*"):
        need(not path.is_symlink() and (path.is_dir() or str(path.relative_to(SITE)) in hashes
             or (path.parent.name=="q38_weave-0.2.0.dist-info" and path.name in
             {"WHEEL","INSTALLER","RECORD","REQUESTED","top_level.txt","direct_url.json"})),"extra file")
    for x,h in hashes.items():
        pin(SITE/x,h)
    return hashes


def pilot(k):
    root=BASE/str(k)/"part-013"
    pin(root/"results.sha256",RESULT[k])
    sp.run(["sha256sum","--quiet","-c","results.sha256"],cwd=root,check=True)
    return root


def setup(stack,key,k):
    need(HERE.resolve()==HERE and HERE.parent==r.N and Path.cwd()==r.HOME[k],"scope")
    q.checked(HERE,key)
    batch.guard(KEY)
    t,data=batch.setup(stack,k,13)
    need(batch.preview(t,data)==q.read(pilot(k)/"plan.json"),"pilot changed")
    return t,data


def entry(t,data,k,root,port,key):
    plan,_=series.entry(t,"A",root.parent/"native",port,data)
    env=dict(t.ctx.env)
    need(plan["arm"]=="A" and not plan["plugin_env"] and not plan["plugin_hashes"]
         and env["VLLM_PLUGINS"]==t.h.BASE and "q38_weave" not in t.h.BASE
         and not {"PYTHONPATH","Q38_WEAVE_MODE","Q38_WEAVE_DIR"}.intersection(env)
         and plan["concurrency"]==32 and not plan["profiling"] and not plan["formal"]
         and plan["common_window"]==r.W and root.name=="candidate","native")
    argv=plan["argv"]
    need(int(argv[argv.index("--max-model-len")+1])==k*1024+512,"deployment")
    add=dict(PYTHONPATH=str(SITE),VLLM_PLUGINS=t.h.BASE+",q38_weave",
             Q38_WEAVE_MODE="verify",Q38_WEAVE_DIR=str(root/"q38_weave"))
    env.update(add)
    plan.update(arm="B",plugin_env=add,plugin_hashes=installed(),wheel=WHEEL,
                stage="S173-unified-numerical-pilot",code=key,reference=RESULT[k],
                diagnostic_only=True,full_complete=False)
    return plan,env


def tag(k):
    return f"tw173-q{k}-"+HERE.name.split(".")[-1].lower()


def serve(t,data,k,key):
    h=t.h
    owner=h.owner_dir()
    need(owner.parent==r.N and owner.name.startswith(tag(k)+".") and r.active()>BUDGET+300,"owner")
    root=owner/"candidate"
    root.mkdir(mode=0o700)
    port=h.open_port()
    plan,env=entry(t,data,k,root,port,key)
    entry_file=root/"ENTRY_PLAN.json"
    h.write(entry_file,plan)
    link=t.f.ref(entry_file)
    service=None
    def abort(*_):
        raise SystemExit(124)
    old=signal.signal(signal.SIGTERM,abort)
    try:
        until=time.monotonic()+BUDGET
        service=h.start(plan["argv"],env,root)
        pid=service.pid
        def start_ticks():
            return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19])
        birth=start_ticks()
        h.write(root/"pid.json",dict(pid=pid,start_ticks=birth))
        url=f"http://127.0.0.1:{port}"
        h.ready(service,url)
        need(service.poll() is None and birth==start_ticks(),"ready")
        q.log("ready",profile=k,owner=owner.name,wheel=WHEEL)
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        result=batch.collect(data,root,url+"/v1/completions",link,until)
        need(service.poll() is None and start_ticks()==birth and result,"service")
        h.write(root/"completed.json",dict(shard=result,entry=link,pid=pid,start_ticks=birth))
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        try:
            if service is not None:
                h.stop(service,root)
        finally:
            signal.signal(signal.SIGTERM,old)
    need(service.returncode==0 and installed()==plan["plugin_hashes"],"exit")
    with (owner/"candidate.sha256").open("x") as f:
        for path in sorted(root.rglob("*")):
            need(not path.is_symlink(),"link")
            if path.is_file():
                f.write(sha256(path.read_bytes()).hexdigest()+"  "+str(path.relative_to(owner))+"\n")


def queue(k,key):
    name=tag(k)
    deadline=time.monotonic()+2000
    q.log("waiting",tag=name,pid=os.getpid(),start_ticks=Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
    while time.monotonic()<deadline and r.active()>BUDGET+600:
        need(not list(r.N.glob(name+".*")),"duplicate")
        if not (r.CONTROL/"tp4.json").exists():
            info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
            if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))==list("2345"):
                break
        time.sleep(3)
    else:
        raise TimeoutError("no slot")
    q.log("admit",tag=name)
    cmd=["python3","-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","90",
         "tp4",name,"--","timeout","-k","95s",str(BUDGET+170)+"s",
         q.PREFIX,"-B",str(HERE/"unified173.py"),"serve",key,str(k)]
    rc=sp.run(cmd,cwd=r.HOME[k]).returncode
    owned=list(r.N.glob(name+".*"))
    q.log("terminal",rc=rc,owners=[o.name for o in owned])
    need(rc==0 and len(owned)==1 and q.read(owned[0]/"exit_code")==0,"MAIN")
    for file in ("SHA256SUMS","candidate.sha256"):
        sp.run(["sha256sum","--quiet","-c",file],cwd=owned[0],check=True)


if __name__=="__main__":
    os.umask(0o077)
    act,key,num=sys.argv[1:]
    k=int(num)
    with ExitStack() as stack:
        t,data=setup(stack,key,k)
        plan,_=entry(t,data,k,Path("/plan/candidate"),1,key)
        if act=="check":
            q.log("ready_offline",profile=k,tag=tag(k),wheel=plan["wheel"],remaining=int(r.active()))
        elif act=="serve":
            serve(t,data,k,key)
        elif act=="queue":
            queue(k,key)
        else:
            raise ValueError(act)
