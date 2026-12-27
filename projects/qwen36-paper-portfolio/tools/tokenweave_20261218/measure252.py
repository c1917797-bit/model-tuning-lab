"""Three new 64K B measurements against the three original, preassigned S206 A services."""
from pathlib import Path
import json
import os
import subprocess as sp
import sys
import time

import queue202 as q
from queue202 import score, check, runner, digest, read, save
from control242 import WHEEL, audit_worker
from plan160 import tag
import deploy183


HERE=Path(__file__).resolve().parent
OLD=q.E/"tw202-pairs.byqoKWRE"
PARENT="8f10598920f0bf346cca573f34c2b9045620d8bc29028e54df3954c8d74b9a24"
REPORT="6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"
PROG=[sys.executable,"-B",str(HERE/"measure252.py")]
CLAIM=q.E/"tw252-claim.json"
PROOF=HERE/"proof64.json"
KEYS=tuple(f"q64-r{i}-b" for i in (1,2,3))
PREFIX="m252-"


def guard(pin):
    check(HERE==Path.cwd()==q.HERE and HERE.name.startswith("tw202-pairs.m252.") and
          digest(OLD/"launch.sha256")==PARENT and digest(OLD/"report64.json")==REPORT,"job")
    # Only the MAIN evidence-directory prefix changes. No change to HTTP behavior.
    for file,pin0,count in [
        ("client160.py","a7ccfd0ddcb0bb08266cbb8d1ce92aeed78c5bf2c0e6a82de6f3572e92b57d6f",1),
        ("run162.py","41954f5ccb9c279c2d09f59393a2d09bc5456c78e08b9a5df965df017eec651a",2)]:
        src=OLD/file
        old=src.read_bytes()
        pattern=b'startswith("tw-"+'
        check(digest(src)==pin0 and old.count(pattern)==count and
              (HERE/file).read_bytes()==old.replace(pattern,b'startswith("tw-m252-"+'),"protocol")
    return q.guard(pin)


def archived():
    raw=sp.check_output([sys.executable,"-B","-"],input=(HERE/"native252.py").read_bytes(),
                        cwd=OLD,timeout=420)
    rows=json.loads(raw)
    check(len(rows)==3 and len(set(a["owner"] for a in rows))==3 and
          rows==[p[0] for p in read(OLD/"report64.json")["pairs"]],"native originals")
    return rows


def context(stamp):
    check(stamp==digest(PROOF) and read(PROOF)["actual_candidate_checks_passed"] is True,"qualification")
    t=score.context(q.D,64)
    t.unified=True
    plan=runner.client.qualification(t,q.PLAN,PROOF,stamp)
    check(plan["release"]==WHEEL==deploy183.WHEEL and plan["slots"][1::2]
          and [s["key"] for s in plan["slots"][1::2]]==list(KEYS),"wheel binding")
    return t,plan


def launch_compatibility(t,plan,rows,*,dry=False):
    for i,(a,slot) in enumerate(zip(rows,plan["slots"][1::2],strict=True),1):
        rec,env=runner.entry(t,plan,slot,HERE,12345,None if dry else digest(PROOF))
        check(a["arm"]=="A" and a["round"]==i==slot["round"] and slot["arm"]=="B"
              and a["inputs"]==plan["request"]["inputs"]["sha256"] and a["protocol"]==slot["common"]
              and a["base_env"]==score.q.sha_env(t.env)==plan["runtime"]["base_env_sha"]
              and a["argv"]==tag(runner.profile(rec["argv"],64))
              and env==dict(t.env,**deploy183.overlay(t,HERE/"candidate"))
              and env["VLLM_PLUGINS"]==t.h.BASE+",q38_weave" and env["Q38_WEAVE_MODE"]=="measure"
              and not rec["profiling"] and slot["wheel"]["sha256"]==WHEEL and slot["plugins"]==deploy183.files(t),
              "conditions")


def inspect(t,plan,key,stamp):
    owner=q.owner(PREFIX+key)
    slot,=[s for s in plan["slots"] if s["key"]==key]
    b,rows=runner.inspect(t,plan,slot,owner,stamp)
    proof=audit_worker(t,owner/"candidate")
    check(proof["pool"]==924 and b["direct_calls"]==proof["proof"]["direct_calls"]>0 and
          b["resident_roundtrips"]==692 and b["eligible"] and b["peak_http"]==32
          and b["wheel"]==WHEEL and not b["diagnostic"],"candidate evidence")
    return dict(row=b,coverage=proof),rows


def report(stamp):
    t,plan=context(stamp)
    rows=archived()
    launch_compatibility(t,plan,rows)
    pairs=[]
    free=[]
    for a,key in zip(rows,KEYS,strict=True):
        stats,raw=score.readback(t,q.E/a["owner"]/"native","A")
        check(all(a[k]==x for k,x in stats.items()),"native raw")
        packet,candidate=inspect(t,plan,key,stamp)
        b=packet["row"]
        check(read(HERE/(key+".json"))==packet and a["warm_apc"]==b["warm_apc"]
              and a["apc_hit_tokens"]==b["apc_hit_tokens"] and a["peak_http"]==b["peak_http"]==32,
              "paired cache state")
        pairs.append((a,b))
        free.append(score.qa.compare_streams(t.h.KEYS,raw,candidate))
    return dict(timing=score.three(pairs,unified=True),pairs=pairs,free_schedule=free,
                reused_native=REPORT,qualification=stamp,wheel=WHEEL,formal=True,lossless=False,accepted=False)


def collect(pin,window,stamp):
    q.live(window)
    check(not CLAIM.exists() and not (HERE/"identity.json").exists() and
          not any(list(q.E.glob("tw-"+PREFIX+k+".*")) for k in KEYS),"unique measurement")
    t,plan=context(stamp)
    launch_compatibility(t,plan,archived())
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],proof=stamp,reused_native=REPORT,bindings=list(KEYS))
    save(CLAIM,ident)
    save(HERE/"identity.json",ident)
    try:
        q.PROGRAM=PROG
        previous=q.handoff()
        for i,key in enumerate(KEYS):
            previous=q.take(pin,window,64,PREFIX+key,previous)
            sp.run([*PROG,"inspect",pin,"64",PREFIX+key],cwd=HERE,check=True)
            if i<2:
                time.sleep(20)
        sp.run([*PROG,"report",pin],cwd=HERE,check=True)
        save(HERE/"terminal.json",dict(timing_only=True,report=digest(HERE/"report64.json")))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


def main(action,pin,*args):
    window=guard(pin)
    if action=="reference":
        rows=archived()
        t=score.context(q.D,64)
        t.unified=True
        plan=deploy183.convert(t,runner.stage.bound(t,q.PLAN))
        launch_compatibility(t,plan,rows,dry=True)
        print([a["owner"] for a in rows],plan["common"],plan["release"])
        return
    if action in ("check","collect"):
        stamp,=args
        if action=="collect":
            return collect(pin,window,stamp)
        t,plan=context(stamp)
        launch_compatibility(t,plan,archived())
        print(stamp,plan["common"],plan["release"])
        return
    ident=read(CLAIM)
    check(read(HERE/"identity.json")==ident and ident["job"]==HERE.name and ident["launch"]==pin
          and ident["proof"]==digest(PROOF) and ident["bindings"]==list(KEYS),"claim")
    stamp=ident["proof"]
    if action in ("report","audit"):
        row=report(stamp)
        if action=="report":
            save(HERE/"report64.json",row)
        else:
            check(json.loads(json.dumps(row))==read(HERE/"report64.json"),"report drift")
        print(json.dumps(row["timing"],sort_keys=True,allow_nan=False))
        return
    check(action in ("run","inspect") and args[0]=="64" and args[1] in [PREFIX+k for k in KEYS],"arm")
    key=args[1][len(PREFIX):]
    if action=="run":
        t=score.context(q.D,64)
        t.unified=True
        return runner.run(t,q.PLAN,PROOF,stamp,key)
    t,plan=context(stamp)
    packet,_=inspect(t,plan,key,stamp)
    save(HERE/(key+".json"),packet)
    q.log("scored",key=key,owner=packet["row"]["owner"],metrics=packet["row"]["metrics"])


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
