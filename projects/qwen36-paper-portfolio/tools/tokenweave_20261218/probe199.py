"""One free diagnostic for the actual unified wheel. No formal qualification or retries."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from unittest.mock import patch

import deploy183 as deploy
import long174 as base
import response179
from plan160 import score, check, digest, read, save, tag
from long174 import lease,runner

HERE=Path(__file__).resolve().parent
OLD="continuation-48h-20261224T090302Z.xcQBvQAK"
WINDOW="d7de45063b97164cd0de8873a26579ab92de58fc98c2b14507a19d51a12c2d87"
CFG="fe6f018d9473590f882eab63c3eab39f07d010fa0d80ab82822933b16d44d1c8"
PRIOR={
32:("tw174-check.Ozx7gRpJ","tw176-control.kg8vZY0o",
    "8c5e77542fceabeafe492d255426b2b2bdf653941109fbf94c7465513221eb81",
    "4abc70765bda47c103e35e18ba1c118ae7af02fdcf7081c7f787feeca5825749"),
64:("tw174-check.GVFrpp0E","tw176-control.fiX64tZe",
    "c73e5bd1102e357e2c4312631475ae5d0e458aaeac785f83674aaf94e3edc5c2",
    "9c351ce41ef659c8f13c8350ab6dc7eb7e063d82cd4536d2433e2a7b61eb38be")}
INTENT="free-unified-diagnostic"


def gate(d,k):
    src=d.parent.parent/OLD
    b,c,h,j=PRIOR[k]
    # The 64K adapter specializes a module once per process. Isolate the older reader.
    proof=json.loads(sp.check_output([sys.executable,"-B",str(HERE/"response179.py"),
          str(d),str(k),str(src/b),str(src/c),h,j],cwd=HERE,timeout=180))
    p=read(src/b/f"result-{k}.json")["proof"]
    check(proof["release_vs_control"]==32 and proof["matched_tokens"]==16384
          and proof["response_control_exact"] and proof["same_geometry"] and proof["same_packet_widths"]==32
          and proof["first_change_records_equal"] and proof["full_changed_streams_reproduced"]==proof["changed"]
          and p["direct_calls"]>0 and p["projection_rows"] and len(set(p["pids"]))==4
          and p["input_checks"]==p["output_checks"]==756*len(p["projection_rows"]),"prior numerical")
    return proof


def label(k):
    return f"tw199-measure{k}-"+HERE.name.split(".")[-1].lower()


def entry(t,plan,root,port,key,meta):
    rec,_=base.spec(t,plan,root,port,key,meta)
    delta=deploy.overlay(t,root)
    env=dict(t.env,**delta)
    check(delta==dict(rec["plugin_env"],Q38_WEAVE_MODE="measure") and deploy.files(t)==rec["plugins"],"overlay")
    rec.update(schema="q38.e2e.diagnostic/v1",plugin_env=delta,env=score.q.sha_env(env),
               intent=INTENT,free=True,formal=False,lossless=False)
    return rec,env


def serve(t,plan,key,meta):
    owner=t.h.owner_dir()
    scope,now,left=lease.live(t,owner)
    check(owner.parent==HERE.parent and owner.name.startswith(label(t.k)+".")
          and scope==meta and left>base.LIMIT[t.k]+300,"admission")
    root=owner/"candidate"
    root.mkdir(mode=0o700)
    port=t.h.open_port()
    rec,env=entry(t,plan,root,port,key,meta)
    save(root/"ENTRY_PLAN.json",rec)
    def execute():
        check(lease.live(t,owner)[0]==meta and entry(t,plan,root,port,key,meta)==(rec,env),"deployment")
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        print("diagnostic-ready",t.k,owner.name,flush=True)
        def limit(k,intent):
            check(intent==INTENT and k==t.k,"client")
            return 780 if k==32 else 1500
        with patch.object(base,"client_limit",limit):
            base.collect(t,root,port,now+base.LIMIT[t.k],tag(rec),intent=INTENT)
    runner.serve(t,root,rec["argv"],env,port,execute)
    check(entry(t,plan,root,port,key,meta)==(rec,env),"changed")
    print("DIAGNOSTIC_TREE",runner.tree(root),flush=True)


def audit(t,plan,key,meta,proof):
    owner,=HERE.parent.glob(label(t.k)+".*")
    score.qa.closed(owner)
    check(lease.closed(t,owner)==meta and owner.resolve()==owner and not (owner/"native").exists(),"owner")
    path=owner/"candidate"
    log=owner/"stdout.log"
    stamp=runner.tree(path)
    check((owner/"SHA256SUMS").read_text().splitlines().count(digest(log)+"  stdout.log")==1 and
          log.read_text().splitlines().count("DIAGNOSTIC_TREE "+stamp)==1,"tree")
    rec=read(path/"ENTRY_PLAN.json")
    check(rec==entry(t,plan,path,rec["port"],key,meta)[0] and
          read(path/"cleanup.json")==dict(pid=read(path/"pid.json")["pid"],server_exit=0),"entry")
    result=read(path/"client/CLIENT_RESULT.json")
    check(result["diagnostic_only"] and result["intent"]==INTENT and result["binding"]==tag(rec),"client")
    stats,rows=score.readback(t,path,"B",unified=True)
    a,aa=score.historical(t,"A")
    check(stats["warm_apc"]==a["warm_apc"] and runner.tree(path)==stamp,"warmups or tree")
    diff=score.qa.compare_streams(t.h.KEYS,aa,rows)
    return dict(profile=t.k,owner=owner.name,entry=tag(rec),tree=stamp,launch=key,
                manifest=digest(owner/"SHA256SUMS"),wheel=base.WHEEL,common=plan["common"],
                proof=proof,A=a,B=stats,changes=score.qa.changes(a["metrics"],stats["metrics"]),
                **diff,formal=False,lossless=False,diagnostic_only=True)


def main(action,d,k,key):
    n=HERE.parent
    check(n.name=="e2e-48h-20261226T102424Z.2xVT5rEr" and HERE.name.startswith("tw199-probe.")
          and digest(HERE/"launch.sha256")==key,"source")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=HERE,check=True)
    lease.WINDOWS[n.name]=(WINDOW,CFG)
    w,meta=lease.bound(d.parent,n)
    t=score.context(d,k)
    t.unified=True
    plan=deploy.convert(t,base.stage160.bound(t,d/"tw160-preflight.SNAKLqFd"))
    check(base.stage160.requests(t)==plan["request"]["request_hashes"],"input")
    if action=="run":
        pin=read(HERE/f"preflight{k}.json")
        check(pin["launch"]==key and pin["common"]==plan["common"] and pin["label"]==label(k)
              and pin["prior"]["matched_tokens"]==16384,"prior")
        serve(t,plan,key,meta)
        return
    proof=gate(d,k)
    if action=="audit":
        result=audit(t,plan,key,meta,proof)
    else:
        check(action=="preflight","command")
        left=lease.remaining(w,time.clock_gettime(time.CLOCK_BOOTTIME),time.time(),
                             Path("/proc/sys/kernel/random/boot_id").read_text().strip(),os.getuid())
        check(left>base.LIMIT[k]+400,"lease")
        trial=entry(t,plan,Path("/plan/candidate"),1,key,meta)[0]
        result=dict(profile=k,label=label(k),common=trial["common"],release=trial["release"],prior=proof,
                    launch=key,requests=len(t.prompts),arm=trial["arm"],formal=False,eligible=False)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    os.umask(0o077)
    act,archive,num,key=sys.argv[1:]
    main(act,Path(archive),int(num),key)
