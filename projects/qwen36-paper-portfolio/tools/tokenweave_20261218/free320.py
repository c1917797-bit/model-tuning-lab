"""One free S320 verification of rc4 without the S311 pair fixture or S315 tracing."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from hold317 import K,KP,WHEEL,receipt306,builder
from trial306 import host,q,r,need,HERE,PREV,parent,rc,prev,workers,ENTRY,REPORT


SOURCE=HERE.parent/"tw317-held.gD4kBBhM"
PIN="f9981bdcce040a2b419eebc2009ab8e70e20ae443fb1430f3386bc586856bdc1"
REVIEW=HERE.parent/"tw317-review.HasuEmcb"
PROG=[q.PREFIX,"-B",str(HERE/"free320.py")]
CLAIM=HERE.parent/"tw320-claim.json"


def name(k,i):
    need(k==32 and i==17,"Q32")
    return "tw320-q32-017-"+HERE.name.split(".")[-1].lower()


def entry(t,data,k,root,port,key):
    spec,env=ENTRY(t,data,k,root,port,key)
    need(env["VLLM_PLUGINS"]==t.h.BASE+",q38_weave" and env["PYTHONPATH"]==str(K/"site")
         and not {"Q311_TRACE","Q315_ROUTE"}.intersection(env),"diagnostic dependency")
    spec.update(stage="S320-unassisted",family="q38_weave-"+builder.VERSION)
    return spec,env


def report(*args):
    capture=StringIO()
    with redirect_stdout(capture):
        REPORT(*args)
    result=json.loads(capture.getvalue())
    root=r.N/result["owner"]/"candidate"
    need(not any((root/n).exists() for n in ("pressure.json","route.jsonl")) and
         result["wheel"]==WHEEL and result["tokens"]>0 and len(set(result["proof"]["pids"]))==4,"worker")
    result.update(free=True,formal=False,lossless=False,causal_attribution=False)
    result["decision"].update(cold=result["proof"]["cold_active"])
    print(json.dumps(result,sort_keys=True,allow_nan=False))


def fixed(pin):
    need(HERE.name.startswith("tw320-free.") and HERE.parent==host.NEW,"scope")
    for folder,p in ((HERE,pin),(K,KP),(SOURCE,PIN),(REVIEW,"0cc7f0aca8c10e682a74b205f24632bbbd28b019af37288da676ca12dd684f68")):
        q.checked(folder,p)
    for f in SOURCE.glob("*.py"):
        need(f.read_bytes()==(HERE/f.name).read_bytes(),"base")
    need(not (HERE/"only").exists(),"no fixture")
    q.pin(REVIEW/"controlled.json","40e7fee664e5a0ae898956c3b39f3acd89fd606d1ed05cb43868fc8c6fb18002")
    v=q.read(REVIEW/"controlled.json")
    need(v["witnessed"] and v["same"]==384 and not v["new"] and len(v["restored"])==25,"controlled")


def prior():
    result=q.read(SOURCE/"result64.json")
    need(q.read(SOURCE/"terminal.json")["decision"]==result["decision"] and
         result["decision"]["witness"] and result["free"] and result["wheel"]==WHEEL
         and result["launch"]==PIN and q.read(r.N/result["owner"]/"exit_code")==0,"64K gate")
    return result


def main(act,pin,k):
    fixed(pin)
    need(k==32 and act in ("check","run","audit","watch"),"arguments")
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        stack.enter_context(builder.configure(K))
        for obj,attr,fn in [(parent,"K",K),(parent,"KP",KP),(parent,"WHEEL",WHEEL),(parent,"PROG",PROG),
                            (parent,"receipt297",receipt306),(parent,"name",lambda k,_:name(k,17)),
                            (rc,"receipt302",receipt306),(rc,"workers",workers),
                            (prev,"K",K),(prev,"WHEEL",WHEEL),(prev,"name",name),
                            (prev,"entry",entry),(prev,"report",report)]:
            stack.enter_context(patch.object(obj,attr,fn))
        if act!="watch":
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"claim")
                prior()
            return prev.child(stack,act,pin,k)
        parent.ready()
        need(not CLAIM.exists() and not list(r.N.glob("tw320-q*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            q.log("await_S317",until=host.STOP)
            while not (SOURCE/"terminal.json").is_file():
                parent.ready()
                need(not (SOURCE/"failure.json").exists(),"64K failed")
                time.sleep(10)
            before=prior()
            data=parent.sp.check_output([q.PREFIX,"-B",str(SOURCE/"hold317.py"),"audit",PIN,"64"],
                                        cwd=r.HOME[64],timeout=300)
            need(data==(SOURCE/"result64.json").read_bytes() and
                 all(x["same"]==384 and not x["frozen_lost"] for x in before["versus_AB"]),"64K audit")
            q.log("gate_passed")
            res=parent.run_stage(pin,32)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,decision=res["decision"]))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
