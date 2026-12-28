"""One natural S306 Q32 service on the failed S303 shard, no retries to force a hit."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import cross303 as prev
from cross303 import host, q, r, need, HERE, PREV, parent, rc
import receipt306
import build306 as builder


REF = HERE.parent/"tw303-cross.mLrjaa78"
PIN = "bfaa3eb3849710518f462fddddc6b0427e93d9c827c1903c46f94095a6e2776f"
RECOVERY = HERE.parent/"tw304-resume.KF161h3v"
K = HERE.parent/"tw306-wheel.bikA8CIQ"
KP = "7579ee8c5a7ca5450f6968dd2d1351861ae000cd24e75e2e72ee138abd9b0167"
WHEEL = "9a7cf568a6c6fb4bb5efa0f0625ef1ef157a76863499c74f576a1e3f8e65ebb8"
PROG = [q.PREFIX,"-B",str(HERE/"trial306.py")]
CLAIM = HERE.parent/"tw306-claim.json"
ENTRY, WORKERS, REPORT = prev.entry, rc.workers, prev.report


def name(k,i):
    need(k==32 and i==17,"Q32 only")
    return "tw306-q32-017-"+HERE.name.split(".")[-1].lower()


def entry(*args):
    spec,env = ENTRY(*args)
    spec.update(stage="S306-cold-shared-neighbor",family="q38_weave-"+builder.VERSION)
    return spec,env


def workers(path,k,hashes):
    proof = WORKERS(path,k,hashes)
    text = "\n".join((path/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    ids = list(map(int,re.findall(r"q38_weave cold active pid=(\d+)\b",text)))
    need(len(ids)<=1 and not set(ids).intersection(proof["pids"]),"cold marker")
    return dict(proof,cold=ids,cold_active=len(ids)==1 and ids==proof["core"])


def report(*args):
    capture = StringIO()
    with redirect_stdout(capture):
        REPORT(*args)
    record = json.loads(capture.getvalue())
    score = record["decision"]
    score["cold"] = record["proof"]["cold_active"]
    score["output_witness"] = score["witness"]
    score["witness"] = score["output_witness"] and score["cold"]
    score["causal_attribution"] = False
    print(json.dumps(record,sort_keys=True,allow_nan=False))


def fixed(pin):
    need(HERE.name.startswith("tw306-trial.") and HERE.parent==host.NEW,"scope")
    for folder,p in ((HERE,pin),(K,KP),(REF,PIN),(prev.K,prev.KP)):
        q.checked(folder,p)
    for f in REF.glob("*.py"):
        need(f.read_bytes()==(HERE/f.name).read_bytes(),"base")
    for f in ("cold305.py","build306.py","build297.py"):
        need((K/f).read_bytes()==(HERE/f).read_bytes(),"candidate")
    need((K/"intake297.py").read_bytes()==builder.cold305.derive((prev.K/"intake297.py").read_bytes()),
         "candidate source")
    need((HERE/"receipt306.py").read_bytes()==(HERE/"receipt302.py").read_bytes().replace(
         b"0.2.2rc2",b"0.2.2rc3"),"version")
    q.pin(RECOVERY/"result32.json","07c924ae0e9b1aec42b5b5be0f06b1010d159b88f6dfefb093eb6dd882820499")
    q.pin(HERE.parent/"tw305-queue.giT0hbRZ/result.json","b33be0a480f9a256ac50635a790e45d0d837012771535d230e36d33f81d7bd63")


def main(act,pin,k):
    fixed(pin)
    need(k==32 and act in ("check","watch","run","audit"),"mode")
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
            return prev.child(stack,act,pin,k)
        parent.ready()
        need(not CLAIM.exists() and not list(r.N.glob("tw306-q*")), "unique")
        ident = dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            q.log("await_S304",until=host.STOP)
            while not (RECOVERY/"terminal.json").is_file():
                parent.ready()
                need(not (RECOVERY/"failure.json").exists(), "S304 not closed")
                time.sleep(12)
            need(q.read(RECOVERY/"terminal.json")["completed"]==[64], "handoff")
            time.sleep(68)
            res = parent.run_stage(pin,32)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,completed=[32],decision=res["decision"]))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
