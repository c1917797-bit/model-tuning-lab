"""Cross-shard rejection test. Keep S302, both A services, prompts and grading frozen."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import clean302 as rc
from clean302 import host, q, r, need, HERE, PREV, prior, builder, parent, K, KP, WHEEL
from clean297 import batch, s, u


REF = HERE.parent/"tw302-clean.TfAZ8qtP"
PIN = "dfa5a54aa7e3e852e3b59bb5881ad165a7ad76d418a2f9a1e9f62c6d15a05367"
PROG = [q.PREFIX,"-B",str(HERE/"cross303.py")]
CLAIM = HERE.parent/"tw303-claim.json"


def name(k,i):
    need(k in (32,64) and i == 17, "cross-shard")
    return f"tw303-q{k}-017-"+HERE.name.split(".")[-1].lower()


def entry(t,data,k,root,port,key):
    spec,env = rc.entry(t,data,k,root,port,key)
    need(data[-1] == 17, "different shard")
    spec.update(stage="S303-independent-shard",reference=prior.base.PINS[k])
    return spec,env


def report(t,data,k,pin,part):
    capture = StringIO()
    with redirect_stdout(capture):
        prior.report(t,data,k,17,pin,part)
    result = json.loads(capture.getvalue())
    score = result["versus_AB"][0]
    root = r.N/result["owner"]/"candidate"
    orig = host.OLD/q.read(part/"A.score.json")["owner"]/"native"
    packets = []
    matches = []
    for path in sorted(root.glob("batch-*")):
        old = orig/path.name
        need((old/"REQUEST.json").read_bytes() == (path/"REQUEST.json").read_bytes(),"request drift")
        streams = list(zip(parent.stream(old),parent.stream(path),strict=True))
        packets.append(sum(x == y for x,y in streams))
        matches.extend(streams)
    need(len(matches)==384 and len(packets)==12 and
         score["exact"] == sum(x[0]==y[0] for x,y in matches) and
         result["reference"] == prior.base.PINS[k], "coverage")
    changed = set(score["different"])
    active = result["proof"]["subblock_active"]
    decision = dict(same=sum(packets), packets=packets, subblock=active, target_exact=2122 not in changed,
                    geometry=result["step_exact"][0], accepted=False,
                    witness=active and sum(packets)==384 and not score["frozen_lost"] and
                    result["correct"][0]==result["correct"][2] and result["step_exact"][0])
    result.update(decision=decision)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


def child(stack,act,pin,k):
    prior.prior.ORDER[k,17] = prior.base.PINS[k]
    part = prior.prior.prior(k,17)
    t,data = batch.setup(stack,k,17)
    plan = batch.preview(t,data)
    release,_ = prior.OLD(t,data,k,Path("/plan/candidate"),1,host.KEY)
    plan.update(plugins=release["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,mode="measure",
                baseline=t.q.digest(host.OLD/f"tw170-batch.8gufva77/{k}/part-017/results.sha256"),
                supplement="d9228ac7b74c054b14828ada4890336bf2fc881be8951ff89000fe3dcf776b6e")
    need(plan==q.read(part/"plan.json") and len(list(batch.groups(data)))==12,"original deployment")
    for obj,attr,fn in [(u,"SITE",K/"site"),(u,"WHEEL",WHEEL),(u,"installed",parent.installed),
                        (u,"entry",entry),(u,"tag",lambda _:name(k,17)),(u,"BUDGET",batch.TIMEOUT),
                        (prior,"name",name),(prior,"WHEEL",WHEEL),(prior,"receipt264",rc.receipt302),
                        (s.audit173.ranks173,"workers",rc.workers)]:
        stack.enter_context(patch.object(obj,attr,fn))
    new,_ = entry(t,data,k,Path("/plan/candidate"),1,pin)
    need(plan["argv"]==data[2].C.digest(new["argv"]) and plan["environment"]==new["base_env_sha"]
         and plan["generation"]==new["generation"] and new["common_window"]==host.W
         and new["plugin_hashes"]!=plan["plugins"] and new["wheel"]!=plan["wheel"],"comparison")
    if act=="check":
        print(name(k,17),batch.TIMEOUT,int(r.active()),WHEEL)
    elif act=="run":
        u.serve(t,data,k,pin)
    else:
        need(act=="audit","action")
        report(t,data,k,pin,part)


def fixed(pin):
    need(HERE.name.startswith("tw303-cross.") and HERE.parent==host.NEW,"scope")
    for folder,key in ((HERE,pin),(REF,PIN),(K,KP),(parent.K,parent.KP)):
        q.checked(folder,key)
    for f in REF.glob("*.py"):
        need(f.read_bytes()==(HERE/f.name).read_bytes(),"S302")
    need((K/"intake297.py").read_bytes()==builder.derive((parent.K/"intake297.py").read_bytes()),
         "short prefix source")
    q.pin(REF/"result32.json","1579badc9b94b129db89b9c5e673f9ed4cc7199e9c406b14810c9ec4b34813c6")


def eligible(k):
    need(q.read(REF/"terminal.json")["completed"]==[32,64],"previous run")
    check = q.read(REF/f"result{k}.json")
    need(check["wheel"]==WHEEL and check["profile"]==k and check["launch"]==PIN,"same candidate")
    return check["decision"]["witness"] is True


def main(act,pin,k):
    fixed(pin)
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        stack.enter_context(builder.configure(K))
        for attr,fn in [("K",K),("KP",KP),("WHEEL",WHEEL),("PROG",PROG),("name",lambda k,_:name(k,17))]:
            stack.enter_context(patch.object(parent,attr,fn))
        if act!="watch":
            need(act in ("check","run","audit"),"mode")
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and
                     q.read(CLAIM)["launch"]==pin and eligible(k),"claim and gate")
            return child(stack,act,pin,k)
        need(k==32 and not CLAIM.exists() and not list(r.N.glob("tw303-q*")),"unique")
        parent.ready()
        ident = dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            q.log("await_S302",until=host.STOP)
            while not (REF/"terminal.json").is_file():
                parent.ready()
                need(not (REF/"failure.json").exists(), "S302 not closed")
                time.sleep(12)
            done, witnesses = [], []
            for length in (32,64):
                if not eligible(length):
                    continue
                time.sleep(68)
                res = parent.run_stage(pin,length)
                done.append(length)
                if res["decision"]["witness"]:
                    witnesses.append(length)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,completed=done,
                                           witnesses=witnesses))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__ == "__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
