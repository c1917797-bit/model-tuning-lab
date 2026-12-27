"""Long native recomputation inside the new wheel. No external scheduling hooks."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import control242 as base
from control242 import q,HERE,check,save,WHEEL
from queue202 import lease
import long174
from native176 import capacity

KEY="verify245-64-"+HERE.name.split(".")[-1].lower()
PROG=[sys.executable,"-B",str(HERE/"control245.py")]


def arm(act,pin):
    t,plan=base.context(64)
    long174.label=lambda k:"tw-"+KEY
    if act=="check":
        rec,env=long174.spec(t,plan,HERE/"candidate",12345,pin,{})
        check(rec["release"]==WHEEL and env["Q38_WEAVE_MODE"]=="verify" and
              env["VLLM_PLUGINS"]==t.h.BASE+",q38_weave" and env["PYTHONPATH"]==str(HERE/"site"),"mode")
        print(KEY,rec["release"],rec["common"])
        return
    if act=="run":
        owner=t.h.owner_dir()
        check(owner.name.startswith("tw-"+KEY+".") and owner.parent==q.E,"owner")
        return long174.serve(t,plan,pin,lease.live(t,owner)[0])
    check(act=="audit","action")
    owner=q.owner(KEY)
    result=long174.audit(t,plan,pin,lease.closed(t,owner))
    root=owner/"candidate"
    log=(root/"server.stdout").read_text(errors="replace")
    check(log.count("weave-oracle-workspace 495452160")==4 and "weave-post-guard" not in log
          and "weave-stream-workspace" not in log and result["proof"]["direct_calls"]>0
          and result["coverage"]["projection_steps"]>0 and result["peak"]==32
          and result["proof"]["resident"]==692 and not list(root.glob("mem*.jsonl")),"oracle coverage")
    print(json.dumps(dict(result,pool=capacity(root,64),launch=pin),sort_keys=True,allow_nan=False))


def main(act,pin,*args):
    check(HERE==q.HERE and HERE.name.startswith("tw202-pairs.verify245."),"scope")
    window=q.guard(pin)
    if act!="collect":
        check(act=="check" or args==("64",KEY),"job")
        return arm(act,pin)
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],formal=False)
    save(q.E/"tw245-claim.json",ident)
    save(HERE/"identity.json",ident)
    try:
        q.PROGRAM=PROG
        q.take(pin,window,64,KEY,None)
        obj=json.loads(sp.check_output([*PROG,"audit",pin,"64",KEY],cwd=HERE,timeout=420))
        save(HERE/"result.json",obj)
        save(HERE/"terminal.json",dict(formal=False,lossless=False,coverage=obj["coverage"]))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
