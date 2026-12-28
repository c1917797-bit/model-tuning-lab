"""Read the closed S303 Q32 service with its actual reader, then dispatch Q64 only."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"tw303-cross.mLrjaa78"
PIN = "bfaa3eb3849710518f462fddddc6b0427e93d9c827c1903c46f94095a6e2776f"
sys.path.insert(0,str(OLD))
import cross303 as prev
from cross303 import host, q, r, need, parent, rc, builder, WHEEL
PROG = [q.PREFIX,"-B",str(HERE/"resume304.py")]
CLAIM = HERE.parent/"tw304-claim.json"


def name(k,i):
    need(k==64 and i==17, "Q64 only")
    return "tw304-q64-017-"+HERE.name.split(".")[-1].lower()


def fixed(pin):
    need(HERE.name.startswith("tw304-resume.") and HERE.parent==host.NEW and prev.HERE==OLD, "scope")
    q.checked(HERE,pin)
    prev.fixed(PIN)
    q.pin(OLD/"failure.json","3756e33fefb4e4c98f687d90fcc441cdc2d6cdcf4b364236960ea957ef276dc5")
    q.pin(prev.REF/"result64.json","c6c101935ef56bbae8a2158c17cb303ada55936fddec11d7f06caa964efd6315")
    q.pin(prev.REF/"terminal.json","018ff2eb19f6a3f89cb594007cb704c0f667b39cfe09d91e64143addaa85386d")
    need(q.read(prev.CLAIM)==q.read(OLD/"identity.json") and q.read(prev.CLAIM)["launch"]==PIN and
         not Path("/proc/3727654/stat").exists(), "previous controller")
    need(not list(host.NEW.glob("tw303-q64-*")), "previous Q64")
    root, = host.NEW.glob("tw303-q32-*")
    q.pin(root/"candidate.sha256","564699c2a7cbe59cb2684995232ecc4a5b02d73b02059bfac189dc422790029c")
    need(q.read(root/"exit_code")==0 and prev.eligible(32) and prev.eligible(64),"release")
    need((OLD/"receipt302.py").read_bytes()==(OLD/"receipt297.py").read_bytes().replace(
         b"0.2.2rc1",b"0.2.2rc2"), "only version marker")


def main(act,pin,k):
    fixed(pin)
    with patch.object(parent,"receipt297",rc.receipt302):
        if k==32:
            need(act=="audit","Q32 already ran")
            return prev.main("audit",PIN,32)
        need(k==64 and act in ("watch","check","run","audit"), "mode")
        with ExitStack() as stack:
            host.bind(stack,prev.PREV,k)
            stack.enter_context(builder.configure(prev.K))
            for attr,fn in [("K",prev.K),("KP",prev.KP),("WHEEL",WHEEL),("PROG",PROG),("HERE",HERE),
                            ("name",lambda k,_:name(k,17))]:
                stack.enter_context(patch.object(parent,attr,fn))
            stack.enter_context(patch.object(prev,"name",name))
            if act!="watch":
                if act!="check":
                    need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"claim")
                return prev.child(stack,act,pin,64)
            parent.ready()
            need(not CLAIM.exists() and not list(host.NEW.glob("tw304-q*")), "unique")
            ident = dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
                ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
            q.save(CLAIM,ident)
            q.save(HERE/"identity.json",ident)
            try:
                result = sp.check_output([*PROG,"audit",pin,"32"],cwd=r.HOME[32],timeout=300)
                need(result==(HERE/"result32.json").read_bytes(),"two independent reads")
                q.log("reopened",profile=32,decision=json.loads(result)["decision"])
                new = parent.run_stage(pin,64)
                q.save(HERE/"terminal.json",dict(formal=False,lossless=False,reopened=[32],completed=[64],
                       witnesses=[x["profile"] for x in (json.loads(result),new) if x["decision"]["witness"]]))
            except BaseException as e:
                q.save(HERE/"failure.json",dict(error=str(e)[:240]))
                raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
