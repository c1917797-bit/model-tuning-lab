"""Observe q38_weave 0.2.0 against sealed S155/S156 native states.

Only the original observer and the prompt ordering are copied. The serving
process receives no native answers. This controller never scores a timing arm.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

import deploy183 as dep
import native176 as n
import observe291 as obs
import queue202 as q
import ranks173
from plan160 import check, digest, read, save, tag

HERE = Path(__file__).resolve().parent
CLAIM = q.E/"tw350-claim.json"
PROG = [sys.executable,"-B",str(HERE/"state350.py")]
WHEEL = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
ARM = {32:("tw154-statea.irlhNCkh","ed749dc9a4c285b169349f11550d995520d75b8b9e6e16d3f8307e8a45574d20",
           "390de5eec40f949507bae38def16e0cd417c581798c029710ee00d261a6b53bd",
           "7f1c6f63bbab1e931d9518c82182592a91aeaa199db0f6e8c803aa1e312eda3c"),
       64:("tw153-q64.iT6iv7O4","9677cc60aca98d8073316b0d312cbc461967f7c2e2ab262c21bd74015ba91384",
           "3eaf66c8e0528f7106159bf218b0f1003e85bcdeef28d72f4986893ce375ace7",
           "d4ccfea3b48bf5e4dad4ed07e80a8a68614c34a9c8fc57953256c398d6f30dad")}


def key(k):
    return "state350-q"+str(k)


def fixed(pin):
    check(HERE==Path.cwd()==q.HERE==n.HERE and HERE.name.startswith("tw202-pairs.state350.")
          and dep.WHEEL==WHEEL,"scope")
    return q.guard(pin)


def pair(k):
    name,entry,receipt,manifest = ARM[k]
    old = q.D.parent/name/"Aobs"
    check(old.resolve(strict=True)==old and digest(old/"ENTRY_PLAN.json")==entry and
          digest(old.parent/"SHA256SUMS")==manifest and read(old.parent/"exit_code")==0,"old arm")
    a = read(old/"ENTRY_PLAN.json")
    t = n.score.context(q.D,k)
    t.unified = True
    plan = q.runner.client.qualification(t,q.PLAN,q.Q/f"proof{k}.json",q.PROOFS[k])
    args = a["argv"]
    if k==64:
        check(args[-2:]==[n.OPTION,"892"],"old cache")
        args = args[:-2]
    check(n.profile(args,k)==plan["runtime"]["common_server"] and a["base_env_sha"]==n.score.q.sha_env(t.env)
          and a["arm"]=="Aobs" and digest(dep.wheel(t))==WHEEL,"runtime")
    packets = n.order174.packets(old,k,receipt)
    order = n.layout(t.h.KEYS,list(map(n.tw_wave.content,t.prompts)),packets["order"])
    files = n.package(order)
    for f in ("tw_observe.py","tw_wave.py","tw_capture.py"):
        x = old/"site"/f
        check(x.resolve(strict=True)==x and digest(x)==a["plugin_hashes"][f],"observer source")
        if f in files:
            check(files[f]==x.read_bytes(),"wave identity")
        files[f] = x.read_bytes()
    # The legacy Q64 projection observer imports tw_lean by its pre-package
    # name. Bind that name to the already installed module, never a copy.
    registrar = obs.REGISTRAR
    if k==64:
        hook = b"        tw_observe.register()"
        check(registrar.count(hook)==1,"registrar")
        registrar = registrar.replace(hook,b"""        import sys
        from q38_weave import tw_lean
        if sys.modules.setdefault("tw_lean",tw_lean) is not tw_lean:
            raise RuntimeError("shadowed projection")
        tw_observe.register()""")
    files["q38_observe291.py"] = registrar
    for f in ("METADATA","entry_points.txt"):
        rel = "q38_observe-0.1.dist-info/"+f
        files[rel] = obs.files()[rel]
    return t,plan,packets,order,files,a


def entry(bundle,root,port,pin,stamp,create=False):
    t,plan,_,order,files,a = bundle
    common = plan["runtime"]["common_server"]
    args = common["argv_template"].copy()
    args[args.index("--port")+1]=str(port)
    check(root.name=="Bobs" and n.profile(args,t.k)==common and n.OPTION not in args,"unmodified capacity")
    pins = n.install(root/"site",files,create)
    overlay = dep.overlay(t,root)
    overlay.update(PYTHONPATH=str(root/"site")+os.pathsep+str(dep.site(t)),
                   VLLM_PLUGINS=t.h.BASE+",q38_wave,q38_observe,q38_weave",
                   Q38_WAVE=str(root/"q38_wave"),Q38_OBSERVE=str(root/"q38_observe"),
                   Q38_OBSERVE_LENGTH=str(1024*t.k))
    env = dict(t.env,**overlay)
    return dict(profile=t.k,owner=root.parent.name,arm="Bobs",intent=n.INTENT,port=port,
                argv=args,main=stamp,launch=pin,plugin_hashes=pins,sources41=a["sources41"],
                source=ARM[t.k][1],order_hash=tag(order),common=plan["common"],
                wheel=dict(sha256=WHEEL,files=dep.files(t)),plugin_env=overlay,
                env=n.score.q.sha_env(env),base_env=n.score.q.sha_env(t.env),formal=False),env


def serve(bundle,pin,stamp):
    t=bundle[0]
    owner=t.h.owner_dir()
    meta,start,left=n.lease.live(t,owner)
    check(owner.parent==q.E and owner.name.startswith("tw-"+key(t.k)+".")
          and meta==stamp and left>2100,"admission")
    root=owner/"Bobs"
    root.mkdir(mode=0o700)
    for f in ("q38_wave","q38_observe","q38_weave"):
        (root/f).mkdir(mode=0o700)
    port=t.h.open_port()
    spec,env=entry(bundle,root,port,pin,stamp,True)
    save(root/"ENTRY_PLAN.json",spec)
    def capture():
        check(entry(bundle,root,port,pin,stamp)==(spec,env),"changed")
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        n.diag.collect(t,root,port,start+1530,tag(spec),intent=n.INTENT)
    n.runner.serve(t,root,spec["argv"],env,port,capture)
    check(entry(bundle,root,port,pin,stamp)==(spec,env),"post")
    print("OBSERVED_TREE",n.runner.tree(root),flush=True)


def audit(bundle,pin,stamp):
    t,plan,old,order,_,_=bundle
    owner=q.owner(key(t.k))
    path=owner/"Bobs"
    n.score.qa.closed(owner)
    check(n.lease.closed(t,owner)==stamp,"owner")
    log=owner/"stdout.log"
    tree=n.runner.tree(path)
    check((owner/"SHA256SUMS").read_text().splitlines().count(digest(log)+"  stdout.log")==1 and
          log.read_text().splitlines().count("OBSERVED_TREE "+tree)==1,"tree")
    spec=read(path/"ENTRY_PLAN.json")
    check(spec==entry(bundle,path,spec["port"],pin,stamp)[0] and
          read(path/"cleanup.json")==dict(pid=read(path/"pid.json")["pid"],server_exit=0),"service")
    result=read(path/"client/CLIENT_RESULT.json")
    check(result["intent"]==n.INTENT and result["diagnostic_only"] and result["binding"]==tag(spec),"intent")
    pool=n.capacity(path,t.k)
    stats,_=n.score.readback(t,path,"A")
    rows=n.order174.packets(path,t.k,stats["client_sha256"])
    trace=path/"q38_wave"
    code=spec["plugin_hashes"]["tw_wave.py"]
    a,api,ah=n.audit_wave.stream(trace,"api",code)
    b,core,bh=n.audit_wave.stream(trace,"core",code)
    check(a!=b and len(list(trace.iterdir()))==2,"traces")
    cases=dict(zip(map(n.tw_wave.content,t.prompts),(rows["rows"][k] for k in t.h.KEYS),strict=True))
    _,_,info=n.natural22.validation(order)(api,core,cases,t.k*1024)
    check(info["verified_native_enqueues"]==34 and info["all_queued_in_dispatch_order"] and
          info["complete_single_wave"] and info["measured_waves"]==[32],"real enqueues")
    proof=ranks173.workers(path,t.k,dep.files(t),mode="measure")
    check(proof["direct_calls"]>0 and proof["mixed_events"]==stats["mixed_steps"] and
          proof["projection_rows"] and proof["resident"]==(692 if t.k==64 else 0),"takeover")
    return dict(owner=owner.name,manifest=digest(owner/"SHA256SUMS"),tree=tree,entry=tag(spec),
                source=spec["source"],api=ah,core=bh,pool=pool,client=stats["client_sha256"],
                projection=proof,transport=n.outcome(old,rows),formal=False)


def child(act,pin,k):
    bundle=pair(k)
    _,stamp=n.lease.bound(q.D.parent,q.E)
    pre=dict(source=ARM[k][1],order=tag(bundle[3]),launch=pin,profile=k,wheel=WHEEL,formal=False)
    if act=="check":
        sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=q.D.parent/ARM[k][0],check=True)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/"Bobs"
            root.mkdir()
            entry(bundle,root,12345,pin,stamp,True)
        print(json.dumps(pre,sort_keys=True))
        return
    check(read(HERE/"identity.json")==read(CLAIM) and read(CLAIM)["plans"][str(k)]==pre,"claim")
    if act=="run":
        return serve(bundle,pin,stamp)
    print(json.dumps(audit(bundle,pin,stamp),sort_keys=True,allow_nan=False))


def main(act,pin,*args):
    w=fixed(pin)
    if act!="collect":
        k=int(args[0])
        check(k in ARM and act in ("check","run","audit") and list(args)==[str(k),key(k)],"mode")
        return child(act,pin,k)
    check(not args and not CLAIM.exists() and not any(list(q.E.glob("tw-"+key(k)+".*")) for k in ARM),"duplicate")
    q.live(w)
    plans={str(k):json.loads(sp.check_output([*PROG,"check",pin,str(k),key(k)],timeout=240)) for k in ARM}
    ident=dict(job=HERE.name,pid=os.getpid(),plans=plans,until=w["utc_stop"],formal=False,
               ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]))
    save(CLAIM,ident)
    save(HERE/"identity.json",ident)
    try:
        q.PROGRAM=PROG
        previous=q.handoff()
        seals={}
        for k in ARM:
            if seals:
                time.sleep(25)
            previous=q.take(pin,w,k,key(k),previous)
            result=json.loads(sp.check_output([*PROG,"audit",pin,str(k),key(k)],timeout=360))
            path=HERE/(key(k)+".json")
            save(path,result)
            seals[key(k)]=digest(path)
            q.log("audited",key=key(k),pool=result["pool"],exact=result["transport"]["all_ids_equal"])
        save(HERE/"terminal.json",dict(arms=seals,formal=False))
    except BaseException as exc:
        save(HERE/"failure.json",dict(error=str(exc)[:240]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
