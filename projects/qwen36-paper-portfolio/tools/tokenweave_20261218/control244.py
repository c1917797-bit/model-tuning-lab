"""Original 32-way thread barrier, with a preselected historical native round."""
import json
import os
import subprocess as sp
import sys
import control242 as base
from control242 import q, HERE, check, read, save, digest, WHEEL
from queue202 import lease,runner,score
from plan160 import tag,profile
import long174
from order174 import compare,packets


KEY="threads244-64-"+HERE.name.split(".")[-1].lower()
PROG=[sys.executable,"-B",str(HERE/"control244.py")]


def prior():
    # Run the old verifier with its own modules, release pins and proof.
    ref=q.E/"tw202-pairs.byqoKWRE"
    check(digest(ref/"launch.sha256")==base.parent.PARENT,"frozen parent")
    result=json.loads(sp.check_output([sys.executable,"-B","-"],input=(HERE/"native244.py").read_bytes(),
                                      cwd=ref,timeout=200))
    path=q.E/result["owner"]/"native"
    check(runner.tree(path)==result["tree"] and result["round"]==1 and result["arm"]=="A","round")
    return result,packets(path,64,result["receipt"])


def setup(pin,owner,port,stamp):
    t,plan=base.context(64)
    slot,=[s for s in plan["slots"] if s["arm"]=="B" and s["round"]==1]
    rec,env=base.entry(t,plan,slot,owner,port,pin,stamp)
    return t,plan,slot,dict(rec,transport="threads"),env


def run(pin):
    t,_=base.context(64)
    owner=t.h.owner_dir()
    stamp,now,left=lease.live(t,owner)
    check(owner.parent==q.E and owner.name.startswith("tw-"+KEY+".") and left>2100,"MAIN")
    port=t.h.open_port()
    t,plan,slot,rec,env=setup(pin,owner,port,stamp)
    root,args,expected,_=runner.deployment(t).materialize(t,plan,slot,owner,port)
    check(env==expected and rec["argv"]==args,"deployment")
    save(root/"ENTRY_PLAN.json",rec)
    def exercise():
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        check(lease.live(t,owner)[0]==stamp,"lease")
        long174.collect(t,root,port,now+1530,tag(rec))
    runner.serve(t,root,args,env,port,exercise)
    print("DIAGNOSTIC_TREE",runner.tree(root),flush=True)


def audit(pin):
    a,old=prior()
    t,_=base.context(64)
    owner=q.owner(KEY)
    score.qa.closed(owner)
    stamp=lease.closed(t,owner)
    root=owner/"candidate"
    tree=runner.tree(root)
    marks=[s for s in (owner/"stdout.log").read_text().splitlines() if s.startswith("DIAGNOSTIC_TREE")]
    check(marks==["DIAGNOSTIC_TREE "+tree] and digest(owner/"stdout.log")+"  stdout.log"
          in (owner/"SHA256SUMS").read_text().splitlines(),"closure")
    x=read(root/"ENTRY_PLAN.json")
    t,plan,slot,rec,env=setup(pin,owner,x["port"],stamp)
    check(x==rec and read(root/"cleanup.json")==dict(pid=read(root/"pid.json")["pid"],server_exit=0),"service")
    runner.deployment(t).verify_stage(t,root,"B",env)
    client=read(root/"client/CLIENT_RESULT.json")
    check(client["binding"]==tag(x) and client["diagnostic_only"] and not x["profiling"],"client")
    stats,_=score.readback(t,root,"B",unified=True)
    data=base.audit_worker(t,root)
    check(a["base_env"]==plan["runtime"]["base_env_sha"] and a["protocol"]==slot["common"]
          and a["inputs"]==plan["request"]["inputs"]["sha256"] and a["argv"]==tag(profile(x["argv"],64))
          and a["warm_apc"]==stats["warm_apc"] and a["apc_hit_tokens"]==stats["apc_hit_tokens"]
          and runner.tree(root)==tree and stats["peak_http"]==32,"changed conditions")
    cur=packets(root,64,stats["client_sha256"])
    return dict(data,tree=tree,owner=owner.name,launch=pin,client=stats["client_sha256"],
                native_owner=a["owner"],native_receipt=a["receipt"],native_metrics=a["metrics"],
                metrics=stats["metrics"],order=cur["order"],vs_a=compare(old,cur),
                wheel=WHEEL,formal=False,lossless=False,transport="threads")


def main(act,pin,*args):
    check(HERE==q.HERE and HERE.name.startswith("tw202-pairs.threads244."),"scope")
    window=q.guard(pin)
    if act=="check":
        a,old=prior()
        t,plan,slot,rec,env=setup(pin,HERE,12345,{})
        check(a["protocol"]==slot["common"] and a["argv"]==tag(profile(rec["argv"],64)),"paired reference")
        print(KEY,a["owner"],WHEEL)
        return
    if act!="collect":
        check(args==("64",KEY),"job")
        if act=="run":
            return run(pin)
        check(act=="audit","action")
        print(json.dumps(audit(pin),sort_keys=True,allow_nan=False))
        return
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(open("/proc/self/stat").read().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],formal=False)
    save(q.E/"tw244-claim.json",ident)
    save(HERE/"identity.json",ident)
    try:
        q.PROGRAM=PROG
        q.take(pin,window,64,KEY,None)
        obj=json.loads(sp.check_output([*PROG,"audit",pin,"64",KEY],cwd=HERE,timeout=420))
        save(HERE/"result.json",obj)
        save(HERE/"terminal.json",dict(formal=False,lossless=False,matched=obj["vs_a"]["matched"]))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
