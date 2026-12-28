"""One real standalone plugin, unchanged client. Two quality witnesses, no new timing."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import trial264 as prior
from trial264 import q, r, s, u, host, batch, need, HERE, PREV, ready, geometry
import build297 as build
import receipt297


REF = HERE.parent/"tw264-release.I8CVvndZ"
PIN = "b01ea31ddaa10d72477fe8bbe876417a7531cbeba5d3e35349b4e9b914884af9"
K = HERE.parent/"tw297-wheel.5Wbu5JcO"
KP = "e6d2d07a6e33da0c4e42261594c821fa05cdd28de751421df9d4bf94676e64f8"
WHEEL = "92f56e37dab035b2f4c2c1ed9ce67c094cfb893b9d534ed7a9dac7158b31f5d5"
PROG = [q.PREFIX,"-B",str(HERE/"clean297.py")]
STAGES = (32,64)
CLAIM = HERE.parent/"tw297-claim.json"


def name(k,i):
    need(k in STAGES and i == 116, "arm")
    return f"tw297-q{k}-116-"+HERE.name.split(".")[-1].lower()


def installed():
    q.checked(K,KP)
    project = prior.prior.TOOLS.parent.parent/"plugin/q38_weave"
    hashes = build.verify(K/build.WHEEL, build.sources(project,K/"intake297.py"), WHEEL)
    build.site_check(K/"site",hashes)
    return hashes


def entry(t,data,k,root,port,key):
    p,env = prior.OLD(t,data,k,root,port,key)
    need(k in STAGES and env["VLLM_PLUGINS"] == t.h.BASE+",q38_weave" and
         env["Q38_WEAVE_MODE"] == "measure" and env["PYTHONPATH"] == str(K/"site") and
         p["wheel"] == WHEEL and set(p["plugin_env"]) == {
         "VLLM_PLUGINS","PYTHONPATH","Q38_WEAVE_MODE","Q38_WEAVE_DIR"} and
         not {"--num-gpu-blocks-override","--middleware"}.intersection(p["argv"]) and
         not p["profiling"],"release")
    p.update(stage="S297-free-MMLU",family="q38_weave-"+build.VERSION,
             diagnostic_only=True,reference=prior.prior.ORDER[k,116],full_complete=False)
    return p,env


def workers(root,k,hashes):
    if k == 64:
        proof = prior.workers(root,k,hashes)
    else:
        proof = receipt297.workers(root,k,hashes,"measure")
        need(k == 32 and proof["resident"] == 0, "Q32 weights")
    text = "\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    need("Overriding num_gpu_blocks" not in text and "weave-post-guard241" not in text
         and (k == 64 or "weave-post-guard" not in text), "unexpected hooks")
    ids = list(map(int,re.findall(r"q38_weave intake active pid=(\d+)\b",text)))
    core = sorted(set(map(int,re.findall(r"EngineCore[^()\n]{0,40}pid=(\d+)\b",text))))
    need(not set(ids).intersection(proof["pids"]) and len(ids) <= 1, "intake marker")
    return dict(proof, intake=ids, core=core, activated=len(ids) == 1 and ids == core)


def child(stack,act,pin,k):
    i = 116
    part = prior.prior.prior(k,i)
    t,data = batch.setup(stack,k,i)
    plan = batch.preview(t,data)
    release,_ = prior.OLD(t,data,k,Path("/plan/candidate"),1,host.KEY)
    plan.update(plugins=release["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,mode="measure")
    need(plan == q.read(part/"plan.json") and len(list(batch.groups(data))) == 12,"original deployment")
    for obj,attr,fn in [(u,"SITE",K/"site"),(u,"WHEEL",WHEEL),(u,"installed",installed),
                        (u,"entry",entry),(u,"tag",lambda _:name(k,i)),(u,"BUDGET",batch.TIMEOUT),
                        (prior,"name",name),(prior,"WHEEL",WHEEL),(prior,"receipt264",receipt297),
                        (s.audit173.ranks173,"workers",workers)]:
        stack.enter_context(patch.object(obj,attr,fn))
    new,_ = entry(t,data,k,Path("/plan/candidate"),1,pin)
    need(plan["argv"] == data[2].C.digest(new["argv"]) and plan["environment"] == new["base_env_sha"]
         and plan["generation"] == new["generation"] and new["common_window"] == host.W
         and new["plugin_hashes"] != plan["plugins"] and new["wheel"] != plan["wheel"],"comparison")
    if act == "check":
        print(name(k,i),batch.TIMEOUT,int(r.active()),WHEEL)
    elif act == "run":
        u.serve(t,data,k,pin)
    else:
        need(act == "audit","action")
        report(t,data,k,i,pin,part)


def stream(folder):
    choices = sorted(q.read(folder/"RESPONSE.json")["choices"],key=lambda y:y["index"])
    need([e["index"] for e in choices] == list(range(32)), "batch")
    return [(e["token_ids"],e["text"],e["finish_reason"],e.get("stop_reason")) for e in choices]


def report(t,data,k,i,pin,part):
    capture = StringIO()
    with redirect_stdout(capture):
        prior.report(t,data,k,i,pin,part)
    result = json.loads(capture.getvalue())
    root = r.N/result["owner"]/"candidate"
    orig = r.N/q.read(part/"A.score.json")["owner"]/"native"
    pairs = []
    for path in sorted(root.glob("batch-*")):
        old = orig/path.name
        need((old/"REQUEST.json").read_bytes() == (path/"REQUEST.json").read_bytes(),"request drift")
        pairs.extend(zip(stream(old),stream(path),strict=True))
    a = result["versus_AB"][0]
    same = sum(x == y for x,y in pairs)
    need(len(pairs) == 384 and a["exact"] == sum(x[0] == y[0] for x,y in pairs) and
         geometry(root)[1]["first"] == 14699 and a["prefill"][1] == [1,29,2] and
         result["correct"][:2] == [24,23], "responses")
    active = result["proof"]["activated"]
    witness = active and same == 384 and not a["frozen_lost"] and result["correct"][2] == 24 and result["step_exact"][0]
    result.update(decision=dict(active=active, target_exact=pairs[52][0] == pairs[52][1], same=same,
                  lengths=[len(x[0]) for x in pairs[52]], ids=a["exact"], frozen_lost=a["frozen_lost"],
                  geometry=result["step_exact"][0], witness=witness, accepted=False))
    print(json.dumps(result,sort_keys=True,allow_nan=False))


def run_stage(pin,k):
    label=name(k,116)
    q.log("waiting",tag=label)
    while True:
        ready()
        need(not list(r.N.glob(label+".*")),"duplicate")
        if (r.CONTROL/"tp4.json").exists():
            time.sleep(8)
            continue
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(6)
            continue
        q.checked(HERE,pin)
        cmd=[q.PREFIX,"-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","60",
             "tp4",label,"--","timeout","-k","95s",str(batch.TIMEOUT+170)+"s",
             *PROG,"run",pin,str(k)]
        q.log("main",tag=label)
        with (HERE/f"run-{k}.log").open("a") as sink:
            ret=sp.run(cmd,cwd=r.HOME[k],stdout=sink,stderr=sp.STDOUT)
        paths=list(r.N.glob(label+".*"))
        if ret.returncode==75 and not paths:
            time.sleep(6)
            continue
        need(ret.returncode==0 and len(paths)==1 and q.read(paths[0]/"exit_code")==0,"terminal")
        break
    q.log("released",owner=paths[0].name)
    result=json.loads(sp.check_output([*PROG,"audit",pin,str(k)],cwd=r.HOME[k],timeout=300))
    q.save(HERE/f"result{k}.json",result)
    q.log("observed",profile=k,witness=result["decision"]["witness"],correct=result["correct"],
          changed=result["introduced"]+result["unresolved"],lost=result["versus_AB"][0]["frozen_lost"])
    return result


def main(act,pin,k):
    need(HERE.name.startswith("tw297-clean.") and HERE.parent==host.NEW and k in STAGES,"scope")
    q.checked(HERE,pin)
    q.checked(REF,PIN)
    q.checked(K,KP)
    q.pin(HERE.parent/"tw296-pair.jauwMG3Z/check.json","65ca27c92936eae66d09cba08bba50e34058ff8f5851896264b5ceb67fcb79e8")
    need((K/"build297.py").read_bytes()==(HERE/"build297.py").read_bytes(),"builder")
    need((HERE/"receipt297.py").read_bytes()==(REF/"receipt264.py").read_bytes().replace(
         b"0.2.1",b"0.2.2rc1"),"rank verifier")
    for f in ("trial211.py","trial212.py","trial264.py","receipt264.py"):
        need((REF/f).read_bytes()==(HERE/f).read_bytes(),"base")
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        if act!="watch":
            need(act in ("check","run","audit"),"action")
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"claim")
            return child(stack,act,pin,k)
        ready()
        need(k==STAGES[0] and not CLAIM.exists() and not list(r.N.glob("tw297-q*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            completed=[]
            for j in STAGES:
                res=run_stage(pin,j)
                completed.append(j)
                if j!=STAGES[-1]:
                    time.sleep(68)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,completed=completed))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
