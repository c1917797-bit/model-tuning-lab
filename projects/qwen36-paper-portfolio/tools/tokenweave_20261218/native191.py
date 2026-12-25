"""One-off diagnostic: same initial four MMLU packets, native math, controlled admissions."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time
import uuid

import gate191 as gate

HERE=Path(__file__).resolve().parent
JOB=HERE.parent/"tw180-release.PXYluumt"
sys.path.insert(0,str(JOB))
import release180 as source
from release180 import batch, r, q, need, series
TOOLS=q.R.parent.parent/"model-tuning-lab"/"projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def geometry(root):
    code="from shapes188 import *; print(json.dumps(geometry(Path(sys.argv[1]))))"
    return json.loads(sp.check_output([q.PREFIX,"-B","-c",code,str(root)],cwd=TOOLS,timeout=60))


def difference(left,right):
    from itertools import zip_longest
    return next((i for i,(l,h) in enumerate(zip_longest(left,right),1) if l!=h),None)


KEY="be93f09511ec13fb6ae869d53d8f2a46f55dc02768030a856c37fcbbbd34adea"
PINS={32:"4321718ca08c6e7035f261fe0ce79f2a4aa5aef939685f970396ced253cdb0bd",
      64:"2516cd4c1d22d1834df5c5d962d90c4a7232ad6c565bbadf5d1a8e24609d1e7d"}
POOL={32:(893,632320),64:(892,709817)}
TIME=780
NATURAL={32:654270,64:735281}


def name(k):
    stage="tw192" if HERE.name.startswith("tw192-natural.") else "tw191"
    return f"{stage}-mmlu{k}-"+HERE.name.split(".")[-1].lower()


def setup(stack,k,key):
    need(HERE.parent==r.N and HERE.name.startswith(("tw191-check.","tw192-natural.")),"scope")
    q.checked(HERE,key)
    source.guard(KEY)
    part=JOB/str(k)/'part-026'
    sp.run([q.PREFIX,"-B","pair186.py",str(JOB),str(k),"26",PINS[k]],cwd=TOOLS,
           stdout=sp.DEVNULL,timeout=90,check=True)
    t,data=batch.setup(stack,k,26)
    frozen=q.read(part/"plan.json")
    plan=batch.preview(t,data)
    need(all(plan[field]==frozen[field] for field in plan if field!="plugins")
         and frozen['release']==KEY and frozen['wheel']==source.u.WHEEL,"deployment")
    score=q.read(part/"B.score.json")
    ref=r.N/score["owner"]/"candidate"
    frames=geometry(ref)[:4]
    packets=list(batch.groups(data))[:4]
    admissions=[]
    for (folder,_,body),frame in zip(packets,frames,strict=True):
        need(body==q.read(ref/folder/"REQUEST.json") and frame['gap']==0,"prompts")
        admissions.append(gate.groups(body["prompt"],frame["prefill"]))
    admissions.append([[gate.stamp(batch.barrier(data)['prompt'][0])]])
    need(len(packets)==4 and [f["first"] for f in frames]==[3147,3179,3211,3243],"packets")
    return t,data,ref,frames,packets,admissions


def files():
    return {"q191_gate.py":(HERE/"gate191.py").read_bytes(),
            "q191_gate-0.1.dist-info/METADATA":b"Metadata-Version: 2.1\nName: q191-gate\nVersion: 0.1\n",
            "q191_gate-0.1.dist-info/entry_points.txt":b"[vllm.general_plugins]\nq191_gate = q191_gate:register\n"}


def entry(t,data,k,root,port,key,admissions):
    plan,_=series.entry(t,"A",root.parent/"native",port,data)
    env=dict(t.ctx.env)
    need(env['VLLM_PLUGINS']==t.h.BASE and 'q38_weave' not in t.h.BASE
         and 'PYTHONPATH' not in env and not plan['plugin_env'] and not plan['plugin_hashes']
         and plan['common_window']==r.W and not plan['profiling'] and not plan['formal'],"native")
    argv=plan["argv"]
    need('--num-gpu-blocks-override' not in argv and '--no-async-scheduling' in argv and
         int(argv[argv.index('--max-model-len')+1])==k*1024+512,"deployment")
    pin=sha256((json.dumps(admissions,sort_keys=True)+'\n').encode()).hexdigest()
    extra=dict(VLLM_PLUGINS=t.h.BASE+",q191_gate",PYTHONPATH=str(root/"control"),
               Q191_CONTROL=str(root),Q191_INPUT_SHA=pin)
    env.update(extra)
    plan.update(stage="S191-native-input-control",arm="C",code=key,diagnostic_only=True,
                reference=PINS[k],packets_used=4,served_rows=128,plugin_env=extra,
                plugin_hashes={n:sha256(v).hexdigest() for n,v in files().items()},
                argv=[*argv,"--num-gpu-blocks-override",str(POOL[k][0])])
    if HERE.name.startswith("tw192-natural."):
        old=q.read(JOB/str(k)/'part-026'/'A.score.json')
        stock=q.read(r.N/old['owner']/'native'/'ENTRY_PLAN.json')
        baseline=list(stock["argv"])
        baseline[baseline.index("--port")+1]=str(port)
        need(argv==baseline and stock["base_env_sha"]==plan["base_env_sha"],"stock comparison")
        plan.update(stage="S192-native-pool-admission-only",arm="D",argv=baseline)
    return plan,env


def serve(t,data,k,key,packets,admissions):
    h=t.h
    owner=h.owner_dir()
    need(owner.parent==r.N and owner.name.startswith(name(k)+".") and r.active()>TIME+320,"owner")
    root=owner/"diagnostic"
    root.mkdir(mode=0o700)
    port=h.open_port()
    plan,env=entry(t,data,k,root,port,key,admissions)
    for n,v in files().items():
        p=root/"control"/n
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:
            f.write(v)
    q.save(root/"input.json",admissions)
    need(digest(root/"input.json")==env["Q191_INPUT_SHA"],"input digest")
    q.save(root/"ENTRY_PLAN.json",plan)
    def abort(*_):
        raise SystemExit(124)
    service=None
    old=signal.signal(signal.SIGTERM,abort)
    try:
        until=time.monotonic()+TIME
        service=h.start(plan["argv"],env,root)
        pid=service.pid
        def ticks():
            return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19])
        birth=ticks()
        q.save(root/"pid.json",dict(pid=pid,start_ticks=birth))
        url=f"http://127.0.0.1:{port}"
        h.ready(service,url)
        need(service.poll() is None and ticks()==birth,"readiness")
        endpoint=url+"/v1/completions"
        nonce=uuid.uuid4().hex
        for folder,_,body in packets+[("retirement-barrier",None,batch.barrier(data))]:
            rec=batch.send(root/folder,endpoint,body,until,f"tw191-{nonce}-{folder}")
            print("sent",folder,rec["tokens"],flush=True)
        need(service.poll() is None and ticks()==birth,"identity")
        q.save(root/"done.json",dict(nonce=nonce,pid=pid,start_ticks=birth))
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        try:
            if service is not None:
                h.stop(service,root)
        finally:
            signal.signal(signal.SIGTERM,old)
    need(service.returncode==0,"server cleanup")


def review(t,data,k,key,ref,frames,packets,admissions):
    owner,=r.N.glob(name(k)+".*")
    need(q.read(owner/"exit_code")==0,"exit")
    sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
    root=owner/"diagnostic"
    plan=q.read(root/"ENTRY_PLAN.json")
    need(plan==entry(t,data,k,root,plan["port"],key,admissions)[0] and
         all((root/"control"/n).read_bytes()==v for n,v in files().items()) and
         digest(root/"input.json")==plan["plugin_env"]["Q191_INPUT_SHA"],"plan")
    done=q.read(root/"done.json")
    need(q.read(root/"cleanup.json")==dict(pid=done["pid"],server_exit=0) and
         q.read(root/"pid.json")=={n:done[n] for n in ("pid","start_ticks")},"service")
    logs=list(map(json.loads,(root/"admission.jsonl").read_bytes().splitlines()))
    need(len({x["pid"] for x in logs})==1 and
         [(x["packet"],x["step"],x["n"]) for x in logs]==[(i,j,len(group))
              for i,p in enumerate(admissions) for j,group in enumerate(p)],"delivery")
    pattern=r"NPU KV cache size:\s+([0-9,]+) tokens"
    origin=r.N/q.read(JOB/str(k)/'part-026'/'A.score.json')['owner']/'native'
    expected=NATURAL[k] if plan["arm"]=="D" else POOL[k][1]
    for src,size in ((root,expected),(ref,POOL[k][1]),(origin,NATURAL[k])):
        log=(src/"server.stdout").read_text(errors="replace")
        need({int(s.replace(",","")) for s in re.findall(pattern,log)}=={size},"capacity")
        if size==NATURAL[k]:
            need("Overriding num_gpu_blocks" not in log,"unexpected pool override")
    result=[]
    for (folder,_,body),p,g in zip(packets,frames,geometry(root),strict=True):
        _,_,outputs=batch.read_http(root/folder,body,f"tw191-{done['nonce']}-{folder}")
        check=lambda src: batch.parse(body,q.read(src/folder/'RESPONSE.json'))
        a,b=check(origin),check(ref)
        need(g["first"]==p["first"] and g['request']==p['request'],"input")
        changed=[p['first']+i for i,(l,v) in enumerate(zip(a,b,strict=True)) if l[0]!=v[0]]
        diff={p['first']+i:difference(l[0],v[0]) for i,(l,v) in enumerate(zip(b,outputs,strict=True)) if l!=v}
        result.append(dict(first=p['first'],prefill=g["prefill"],matched=g['prefill']==p['prefill']
                      and g['gap']==p['gap'],full_steps=g['steps']==p['steps'],native_changes=changed,
                      ids_text_finish_differences=diff,verified=len(outputs)-len(diff),
                      reproduced=[i for i in changed if i not in diff]))
    batch.read_http(root/"retirement-barrier",batch.barrier(data),f"tw191-{done['nonce']}-retirement-barrier")
    return dict(capacity=expected,arm=plan["arm"],owner=owner.name,manifest=digest(owner/"SHA256SUMS"),entry=digest(root/"ENTRY_PLAN.json"),
                admission=digest(root/"admission.jsonl"),profile=k,output=result,formal=False,lossless=False)


def main(action,k,key):
    with ExitStack() as stack:
        t,data,ref,frames,packets,admissions=setup(stack,k,key)
        if action=="run":
            serve(t,data,k,key,packets,admissions)
        elif action=="audit":
            print(json.dumps(review(t,data,k,key,ref,frames,packets,admissions),sort_keys=True))
        else:
            need(action=="check","action")
            plan,_=entry(t,data,k,Path("/preview/diagnostic"),1,key,admissions)
            print(name(k),plan["plugin_env"]["Q191_INPUT_SHA"],int(r.active()))


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
