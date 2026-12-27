"""User-install diagnostic with a regular venv, real CLI and default plugin settings."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
import time

from control242 import q, context, check, digest, read, save, HERE, WHEEL
from queue202 import lease, runner, score
from plan160 import profile, tag
from native176 import capacity
from order174 import compare, packets
import deploy183
import long174
import proof249


PROGRAM=[sys.executable,"-B",str(HERE/"control249.py")]
VENV=q.L/"tw246-installb.Q6m65f3b"/"env"
SITE=VENV/"lib/python3.12/site-packages"
PY=VENV/"bin/python"
REF=q.E/"tw202-pairs.byqoKWRE"
PINS={32:"fe15c4735955e292d0f95063eb22697c121ae466440c30e47d62ca04224bf0e8",
      64:"6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"}
PROBE="""
import sys, os, importlib.metadata as m, importlib.util as u, json
from pathlib import Path
assert sys.prefix==sys.argv[1]
ep,=[e for e in m.entry_points(group="vllm.general_plugins") if e.name=="q38_weave"]
assert ep.value=="q38_weave:register" and ep.dist.version=="0.2.1"
assert not any(k.startswith("Q38_WEAVE") for k in os.environ)
assert all(m.version(k).split("+")[0]=="0.30.0" for k in ("vllm","vllm-ascend"))
print(json.dumps([u.find_spec("q38_weave").origin,str(Path(sys.executable).resolve())]))
"""


def label(k):
    return f"install249-{k}-"+HERE.name.split(".")[-1].lower()


def guard(pin):
    check(HERE==q.HERE==Path.cwd() and HERE.name.startswith("tw202-pairs.install249."),"controller")
    return q.guard(pin)


def environment(t,tmp):
    # Extract the vendor image's existing library paths. Only the venv supplies the new package.
    check(digest(VENV.parent/"report.json")=="2cb6d1dd3fa0652e8c8c2ca6d5e0e0784f2b82600689cdfe27a9d39f664c8af9"
          and digest(VENV/"pyvenv.cfg")=="7d2f9c29a7d243dff937f25ea7bb55d285e844804a78cdbd7c269cec59812efc"
          and read(VENV.parent/"report.json")["wheel"]==WHEEL,"user venv")
    files=deploy183.files(t)
    check(SITE.resolve(strict=True)==SITE and all((SITE/name).resolve(strict=True)==SITE/name
          and digest(SITE/name)==h for name,h in files.items()),"installed payload")
    check({f.name for f in SITE.iterdir()}=={"q38_weave","q38_weave-0.2.1.dist-info"}
          and {str(f.relative_to(SITE)) for f in (SITE/"q38_weave").iterdir()}==
              {f for f in files if f.endswith(".py")},"site isolation")
    check(t.env["VLLM_PLUGINS"]==t.h.BASE and "PYTHONPATH" not in t.env,"original environment")
    base=json.loads(sp.check_output([t.original[0],"-B","-c",
              "import json,os;print(json.dumps(dict(os.environ)))"],env=t.env,timeout=25))
    check(base["VLLM_PLUGINS"]==t.h.BASE and base["ASCEND_RT_VISIBLE_DEVICES"]=="0,1,2,3" and
          all(v and not (Path(v)/"q38_weave").exists()
              for v in base["PYTHONPATH"].split(os.pathsep)),"injected module")
    check(re.fullmatch(r"/tmp/qw249-[a-z0-9_]{8}",str(tmp)),"temporary directory")
    del base["PYTHONHOME"]
    base.update(VIRTUAL_ENV=str(VENV),PATH=str(VENV/"bin")+":"+base["PATH"],TMPDIR=str(tmp))
    env=dict(base,VLLM_PLUGINS=t.h.BASE+",q38_weave")
    path,python=json.loads(sp.check_output([str(PY),"-B","-c",PROBE,str(VENV)],env=env,timeout=45))
    check(Path(path)==SITE/"q38_weave/__init__.py" and
          Path(python)==Path(t.original[1]).with_name("python3.12").resolve(strict=True),"console interpreter")
    return env,score.q.sha_env(base),files


def build(t,plan,root,port,pin,stamp,tmp):
    env,original,files=environment(t,tmp)
    args=plan["runtime"]["common_server"]["argv_template"].copy()
    args[args.index("--port")+1]=str(port)
    check(args[:4]==t.original[:4] and profile(args,t.k)==plan["runtime"]["common_server"],"native argv")
    args[0]=str(PY)
    return dict(job=HERE.name,profile=t.k,owner=root.parent.name,arm="B",launch=pin,main=stamp,
                wheel=WHEEL,base_env=score.q.sha_env(t.env),venv_env=original,env=score.q.sha_env(env),
                files=files,command_sha=digest(Path(args[1])),argv=args,plugins=env["VLLM_PLUGINS"],
                port=port,tmp=str(tmp),common=plan["common"],formal=False,profiling=False,
                inputs=plan["request"]["inputs"]["sha256"],diagnostic_only=True),env


def receipt_tree(directory):
    proof249.folder(directory)
    paths={}
    roots=list(directory.glob("q38-weave-*"))
    check(len(roots)==4,"temporary worker count")
    for d in roots:
        proof249.folder(d)
        for f in sorted(d.rglob("*")):
            if f.is_dir():
                proof249.folder(f)
            else:
                paths[str(f.relative_to(directory))]=proof249.sha256(proof249.contents(f)).hexdigest()
    check(paths,"no receipts")
    return tag(paths)


def archive(root,tmp):
    before=receipt_tree(tmp)
    dst=root/"workers"
    dst.mkdir(mode=0o700)
    for d in tmp.glob("q38-weave-*"):
        shutil.copytree(d,dst/d.name,symlinks=True)
    check(before==receipt_tree(tmp)==receipt_tree(dst),"post-exit archival")
    save(root/"receipts.json",dict(files=before))


def prior(k):
    # Bind the original native service and its client evidence, without repurposing its qualification.
    report=REF/f"report{k}.json"
    check(digest(report)==PINS[k] and read(REF/"terminal.json")["reports"][(k==64)]==PINS[k],"S206")
    a=read(report)["pairs"][0][0]
    owner=q.owner(f"q{k}-r1-a")
    score.qa.closed(owner)
    path=owner/"native"
    check(a["arm"]=="A" and a["round"]==1 and a["owner"]==owner.name and a["wheel"] is None
          and runner.tree(path)==a["tree"] and ("PAIR_TREE "+a["tree"]) in
          (owner/"stdout.log").read_text().splitlines(),"native original")
    return a,packets(path,k,a["receipt"])


def run(pin,k):
    t,plan=context(k)
    owner=t.h.owner_dir()
    stamp,start,left=lease.live(t,owner)
    check(owner.parent==q.E and owner.name.startswith("tw-"+label(k)+".") and left>2100,"MAIN")
    root=owner/"candidate"
    root.mkdir(mode=0o700)
    tmp=Path(tempfile.mkdtemp(prefix="qw249-",dir="/tmp"))
    port=t.h.open_port()
    spec,env=build(t,plan,root,port,pin,stamp,tmp)
    save(root/"ENTRY_PLAN.json",spec)
    def exercise():
        check(lease.live(t,owner)[0]==stamp,"lease")
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        long174.collect(t,root,port,start+1530,tag(spec))
    runner.serve(t,root,spec["argv"],env,port,exercise)
    archive(root,tmp)
    print("DIAGNOSTIC_TREE",runner.tree(root),flush=True)


def audit(pin,k):
    t,plan=context(k)
    owner=q.owner(label(k))
    stamp=lease.closed(t,owner)
    score.qa.closed(owner)
    root=owner/"candidate"
    tree=runner.tree(root)
    marks=[s for s in (owner/"stdout.log").read_text().splitlines() if s.startswith("DIAGNOSTIC_TREE")]
    check(marks==["DIAGNOSTIC_TREE "+tree] and digest(owner/"stdout.log")+"  stdout.log"
          in (owner/"SHA256SUMS").read_text().splitlines(),"closure")
    x=read(root/"ENTRY_PLAN.json")
    tmp=Path(x["tmp"])
    check(x==build(t,plan,root,x["port"],pin,stamp,tmp)[0] and
          read(root/"cleanup.json")==dict(pid=read(root/"pid.json")["pid"],server_exit=0),"service")
    check(receipt_tree(root/"workers")==read(root/"receipts.json")["files"],"archive")
    proof=proof249.workers(root,k,x["files"],tmpdir=tmp,archived=root/"workers")
    client=read(root/"client/CLIENT_RESULT.json")
    check(client["binding"]==tag(x) and client["diagnostic_only"] and not x["profiling"],"client")
    stats,_=score.readback(t,root,"user-install")
    log="\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    g=t.cap.geometry(log,32*k*1024-stats["apc_hit_tokens"])
    hits,steps=score.qa.timeline(log,g)
    check(proof["projection_rows"]==hits[:1] and hits and proof["direct_calls"]>0
          and proof["mixed_events"]==steps["mixed_steps"] and proof["resident"]==(692 if k==64 else 0)
          and proof["input_checks"]==proof["output_checks"]==0,"default takeover")
    a,old=prior(k)
    args=[t.original[0],*x["argv"][1:]]
    check(a["base_env"]==x["base_env"] and a["inputs"]==x["inputs"] and a["protocol"]==x["common"]
          and a["argv"]==tag(profile(args,k)) and a["warm_apc"]==stats["warm_apc"]
          and a["apc_hit_tokens"]==stats["apc_hit_tokens"] and stats["peak_http"]==32
          and runner.tree(root)==tree,"changed reference")
    cur=packets(root,k,stats["client_sha256"])
    return dict(profile=k,owner=owner.name,launch=pin,entry=tag(x),tree=tree,wheel=WHEEL,proof=proof,
                pool=capacity(root,k),metrics=stats["metrics"],client=stats["client_sha256"],
                native_owner=a["owner"],native_metrics=a["metrics"],vs_a=compare(old,cur),
                formal=False,lossless=False,diagnostic_only=True)


def main(action,pin,*args):
    window=guard(pin)
    if action=="check":
        for k in (32,64):
            a,_=prior(k)
            t,plan=context(k)
            with tempfile.TemporaryDirectory(prefix="qw249-",dir="/tmp") as folder:
                spec,_=build(t,plan,HERE/"candidate",12345,pin,{},Path(folder))
                check(a["protocol"]==spec["common"] and a["inputs"]==spec["inputs"],"reference")
                print(k,spec["argv"][0],spec["common"],spec["wheel"])
        return
    if action!="collect":
        k,key=args
        k=int(k)
        check(k in (32,64) and key==label(k),"scope")
        if action=="run":
            return run(pin,k)
        check(action=="audit","action")
        print(json.dumps(audit(pin,k),sort_keys=True,allow_nan=False))
        return
    k=int(args[0])
    check(k in (32,64) and len(args)==1,"profile")
    key=label(k)
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],key=key,formal=False)
    save(q.E/f"tw249-{k}-claim.json",ident)
    save(HERE/f"identity{k}.json",ident)
    try:
        q.PROGRAM=PROGRAM
        q.take(pin,window,k,key,None)
        obj=json.loads(sp.check_output([*PROGRAM,"audit",pin,str(k),key],cwd=HERE,timeout=420))
        save(HERE/f"result{k}.json",obj)
        save(HERE/f"terminal{k}.json",dict(formal=False,lossless=False,matched=obj["vs_a"]["matched"],
                                         result=digest(HERE/f"result{k}.json")))
    except BaseException as e:
        save(HERE/f"failure{k}.json",dict(error=str(e)[:250]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
