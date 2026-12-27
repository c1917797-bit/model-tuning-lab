"""One Q64 diagnostic: same native intake as S207 R3, with the original pool."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time
from unittest.mock import patch

from control207 import HERE, REPORT, check, digest, n, pair, q, read, response179, save

C=q.E/"tw202-pairs.control207.vjNGAcT1"
CPIN="7b675ab721e85fe4c51634bbfff58e9dfcf4b5beed3f696aae8b2cf91a31bdee"
AUDIT="b5bd924ba207b2fae876e7a3ee2dab7b327668db0a76bfc7d087dd057d3ecad8"
OLD="ctrl207-r3"
KEY="pool224-r3"
PROGRAM=[sys.executable,"-B",str(HERE/"pool224.py")]
ENTRY=n.entry
CAPACITY=n.capacity


def natural(argv):
    check(argv[-2:]==[n.OPTION,"924"] and
          not any(x.split("=")[0].replace("_","-")==n.OPTION for x in argv[:-2]),"pool option")
    return argv[:-2]


def entry(*args,**kw):
    spec,env=ENTRY(*args,**kw)
    spec["argv"]=natural(spec["argv"])
    return spec,env


def capacity(path,k,expected=None):
    value=CAPACITY(path,k)
    check(k==64 and expected==value==924,"natural KV pool")
    return value


def bind(pin):
    check(HERE.name.startswith("tw202-pairs.pool224.") and digest(C/"launch.sha256")==CPIN and
          digest(C/(OLD+".audit.json"))==AUDIT and
          read(C/"terminal.json")==dict(formal=False,lossless=False,reason="completed"),"reference")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=C,check=True)
    check(all(digest(f)==digest(HERE/f.name) for f in C.glob("*.py")),"unchanged runner")
    return q.guard(pin)


def inputs():
    t,plan,a,s=pair(OLD)
    ca=read(C/(OLD+".audit.json"))
    base=q.owner("q64-r3-a")/"native"
    check(CAPACITY(base,64)==924 and s[2]==ca["blocks"]==892 and ca["three"]["response_control_exact"]
          and ca["formal_report"]==REPORT and ca["source"]==s[0],"frozen reference")
    path=q.owner(OLD)
    check(ca["owner"]==path.name and digest(path/"SHA256SUMS")==ca["manifest"],"witness")
    old=read(path/"native/ENTRY_PLAN.json")
    check(n.tag(old)==ca["entry"] and old["order_hash"]==n.tag(s[1]) and
          old["argv"][-2:]==[n.OPTION,"892"],"reference entry")
    return t,plan,a,(s[0],s[1],924,s[3],s[4]),old


def child(action,pin):
    t,plan,a,src,old=inputs()
    _,stamp=n.lease.bound(t.d.parent,q.E)
    n.label=lambda k:"tw-"+KEY
    with patch.object(n,"entry",entry),patch.object(n,"capacity",capacity):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            root=Path(folder)/"native"
            root.mkdir()
            spec,_=entry(t,plan,root,old["port"],pin,stamp,src,True)
            check(spec["argv"]==old["argv"][:-2] and
                  all(spec[k]==old[k] for k in ("order_hash","common","source","plugins","base_env")),"pool only")
            proof=dict(key=KEY,pool=924,reference_pool=892,order=spec["order_hash"],
                       source=src[0],report=REPORT,reference=AUDIT,formal=False)
        if action=="check":
            return save(HERE/"plan.json",proof)
        check(read(HERE/"plan.json")==proof,"preflight")
        if action=="run":
            return n.serve(t,plan,pin,stamp,src)
        check(action=="audit","action")
        result=n.audit(t,plan,pin,stamp,src)
    d=n.order174.packets(q.E/result["owner"]/"native",64,result["client"])
    b=src[3]
    three=response179.compare(a,b,d)
    check(three["release_vs_control"]==result["comparison"]["matched"] and
          result["order"]["verified_native_enqueues"]==34 and result["order"]["complete_single_wave"]
          and result["order"]["all_queued_in_dispatch_order"],"admission")
    stats=dict(result,three=three,plan=proof,vs_formal_a=n.order174.compare(a,d),
               reference_start_matches=sum(b["start"][k]==d["start"][k] for k in b["order"]))
    print(json.dumps(stats,sort_keys=True,allow_nan=False))


def watch(pin,window):
    serial=q.L/"tw209-serial.TRU5Lrmx"
    probe=q.L/"tw221-probe.v1BBumQt"
    q.log("await_accuracy",before="Q32-009 and queue probe")
    while True:
        q.live(window)
        check(not any((x/"failure.json").exists() for x in [serial,probe]),"accuracy interrupted")
        if (serial/"audit32-9.json").is_file() and (probe/"terminal.json").is_file():
            break
        time.sleep(10)
    check(digest(serial/"launch.sha256")=="ef553f7137db66527c986a39e869dc516ebb7a143ebc3e8cd546e5ff3fc1e2df"
          and digest(probe/"launch.sha256")=="574be30ee3839a1cd429bfd29853f8ab0c8de6d98d241e83b2b4e62c791bbe44"
          and read(probe/"terminal.json")==dict(formal=False,lossless=False),"handoff")
    bind(pin)
    q.PROGRAM=PROGRAM
    q.take(pin,window,64,KEY,None)
    row=json.loads(sp.check_output([*PROGRAM,"audit",pin,"64",KEY],cwd=HERE,timeout=420))
    save(HERE/"audit.json",row)
    q.log("diagnostic_only",result=row["three"])


if __name__=="__main__":
    os.umask(0o077)
    act,pin,*args=sys.argv[1:]
    window=bind(pin)
    if act=="watch":
        q.live(window)
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=window["utc_stop"],formal=False)
        save(q.E/"tw224-claim.json",ident)
        save(HERE/"identity.json",ident)
        try:
            watch(pin,window)
            save(HERE/"terminal.json",dict(formal=False,lossless=False,audit=digest(HERE/"audit.json")))
        except BaseException as e:
            save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise
    else:
        check(args==["64",KEY],"scope")
        child(act,pin)
