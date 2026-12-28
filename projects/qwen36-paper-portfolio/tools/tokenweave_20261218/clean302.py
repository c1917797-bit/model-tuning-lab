"""Pair the independent sub-block variant with the same retained native shard."""
from contextlib import ExitStack
from io import StringIO
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import clean297 as parent
from clean297 import host, q, r, need, HERE, PREV, prior
import receipt302
import build302 as builder


REF = HERE.parent/"tw297-clean.YK3HlfvH"
PIN = "f758b799e5a2b9fad46cea48e3ee997bc9ca156138ed34161900fdf556a32f61"
K = HERE.parent/"tw302-wheel.7TeeP5sW"
KP = "160ef1007867635c4b8ef75ff1a6026456bffab2cae98ba76fbac647715ba7b9"
WHEEL = "a6c125d79d6c70c00146b397b1937af72e9687a80bec8bd614dc503579e62c7b"
CLAIM = HERE.parent/"tw302-claim.json"
PROG = [q.PREFIX,"-B",str(HERE/"clean302.py")]
ENTRY = parent.entry
WORKERS = parent.workers
REPORT = parent.report


def name(k,i):
    need(k in (32,64) and i == 116, "scope")
    return f"tw302-q{k}-116-"+HERE.name.split(".")[-1].lower()


def entry(*args):
    spec, env = ENTRY(*args)
    spec.update(stage="S302-MMLU-subblock-trial",family="q38_weave-"+builder.VERSION)
    return spec, env


def workers(path,k,hashes):
    proof = WORKERS(path,k,hashes)
    text = "\n".join((path/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    ids = list(map(int,re.findall(r"q38_weave subblock active pid=(\d+)\b",text)))
    need(len(ids) <= 1 and not set(ids).intersection(proof["pids"]), "marker")
    return dict(proof, subblock=ids, subblock_active=len(ids)==1 and ids==proof["core"])


def report(*args):
    capture = StringIO()
    with redirect_stdout(capture):
        REPORT(*args)
    data = json.loads(capture.getvalue())
    score = data["decision"]
    score["subblock"] = data["proof"]["subblock_active"]
    score["witness"] = score["witness"] and score["subblock"]
    score["last_batch_equal"] = not any(15019 <= i < 15051 for i in data["versus_AB"][0]["different"])
    print(json.dumps(data,sort_keys=True,allow_nan=False))


def fixed(pin):
    need(HERE.name.startswith("tw302-clean.") and HERE.parent==host.NEW, "folder")
    q.checked(HERE,pin)
    q.checked(REF,PIN)
    q.checked(K,KP)
    for name in ("trial211.py","trial212.py","trial264.py","receipt264.py","clean297.py",
                 "build297.py","receipt297.py"):
        need((REF/name).read_bytes() == (HERE/name).read_bytes(),"base")
    for name in ("build302.py","build297.py","subblock301.py"):
        need((K/name).read_bytes() == (HERE/name).read_bytes(),"variant")
    q.checked(parent.K,parent.KP)
    need((K/"intake297.py").read_bytes() == builder.derive((parent.K/"intake297.py").read_bytes()),
         "short prefix source")
    need((HERE/"receipt302.py").read_bytes()==(REF/"receipt264.py").read_bytes().replace(
         b"0.2.1",b"0.2.2rc2"),"reader")
    q.pin(REF/"result32.json","bde75f796b9cc18c892e95c17409b688164aef0be8b873545b5444a18203a794")
    q.pin(HERE.parent/"tw301-impact.gcBimkja/impact.json",
          "09b7279425ecedf2f21967dd43ac92cfec0101342b06ffac7a67f5647ea4d342")


def main(act,pin,k):
    fixed(pin)
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        stack.enter_context(builder.configure(K))
        for attr,fn in [("entry",entry),("workers",workers),("report",report),("name",name),
                        ("K",K),("KP",KP),("WHEEL",WHEEL),("PROG",PROG),("receipt297",receipt302)]:
            stack.enter_context(patch.object(parent,attr,fn))
        if act != "watch":
            need(act in ("check","run","audit"), "mode")
            if act != "check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"claim")
            return parent.child(stack,act,pin,k)
        need(k==32 and not CLAIM.exists() and not list(r.N.glob("tw302-q*")), "unique")
        parent.ready()
        ident = dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            q.log("await_S297", until=host.STOP)
            while not (REF/"terminal.json").is_file():
                parent.ready()
                need(not (REF/"failure.json").exists(), "S297 not closed")
                time.sleep(12)
            need(q.read(REF/"terminal.json")["completed"]==[32,64], "completion")
            done = []
            for length in (32,64):
                time.sleep(68)
                res = parent.run_stage(pin,length)
                done.append(length)
                if not res["decision"]["witness"]:
                    break
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,completed=done,
                   both_witness=done==[32,64] and res["decision"]["witness"]))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__ == "__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
