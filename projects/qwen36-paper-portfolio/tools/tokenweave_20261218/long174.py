"""Quality only. One fresh S171 deployment on frozen long inputs. Never qualify timing."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess as sp
import sys
import threading
import time
import zipfile

import lease169 as lease
import ranks173
import run162 as runner
import stage160
from client160 import sampling
from plan160 import score, check, digest, read, save, tag, profile


WHEEL="044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
HERE=Path(__file__).resolve().parent
LIMIT={32:1450,64:2450}


def client_limit(k,intent):
    """Include verify-mode per-layer comparisons without extending the arm.

    Deadline still takes the minimum with the boot-clock stop minus 180 s.
    The performance client is separate and never uses this allowance.
    """
    check(k in LIMIT and intent in ("free-numerical","controlled-native-enqueue"),"diagnostic")
    if k==32:
        return 780
    return 2000 if intent=="free-numerical" else 1500


def payload(site):
    wheel=site.parent/"q38_weave-0.2.0-py3-none-any.whl"
    check(digest(wheel)==WHEEL and site.resolve(strict=True)==site,"release")
    with zipfile.ZipFile(wheel) as z:
        names=[n for n in z.namelist() if n.endswith((".py","entry_points.txt","METADATA"))]
        check(len(names)==len(set(names))==9,"layout")
        hashes={n:sha256(z.read(n)).hexdigest() for n in names}
    for path in site.rglob("*"):
        check(not path.is_symlink() and (path.is_dir() or path.relative_to(site).as_posix() in hashes
              or (path.parent.name=="q38_weave-0.2.0.dist-info" and path.name in
              {"WHEEL","INSTALLER","RECORD","REQUESTED","top_level.txt","direct_url.json"})),"extra file")
    check(all(digest(site/n)==h for n,h in hashes.items()),"installed code")
    return hashes


def spec(t,plan,root,port,key,meta):
    site=t.d/"tw171-wheel.YYxI0pgH/site"
    common=plan["runtime"]["common_server"]
    args=common["argv_template"].copy()
    args[args.index("--port")+1]=str(port)
    check(root.name=="candidate" and profile(args,t.k)==common and
          t.env["VLLM_PLUGINS"]==t.h.BASE and "q38_weave" not in t.h.BASE
          and not {"PYTHONPATH","Q38_WEAVE_MODE","Q38_WEAVE_DIR"}.intersection(t.env),"stock")
    delta=dict(PYTHONPATH=str(site),VLLM_PLUGINS=t.h.BASE+",q38_weave",
               Q38_WEAVE_MODE="verify",Q38_WEAVE_DIR=str(root/"q38_weave"))
    env=dict(t.env,**delta)
    return dict(schema="q38.long-verification/v1",owner=root.parent.name,arm="B",profile=t.k,
                release=WHEEL,plugins=payload(site),launch=key,main=meta,common=plan["common"],
                native_plan=stage160.BIND[t.k],port=port,argv=args,plugin_env=delta,
                base_env=score.q.sha_env(t.env),env=score.q.sha_env(env),formal=False,
                diagnostic_only=True,simultaneous=True,profiling=False),env


def collect(t,root,port,until,binding,*,intent="free-numerical"):
    """Use installed request_case and the S26/S53 metrics cadence with a common clock."""
    path=root/"client"
    path.mkdir(mode=0o700)
    base=f"http://127.0.0.1:{port}"
    deadline=t.wire.Deadline(until,client_limit(t.k,intent))
    summary=dict(schema="q38.weave.long-check/v1",arm=root.name,intent=intent,
                 binding=binding,diagnostic_only=True,concurrency=32,warmups=[],measured=[],error=None)
    def release():
        summary["release_ns"]=time.monotonic_ns()
    gate=threading.Barrier(33,action=release)
    def request(i):
        return t.wire.request_case(base,t.h.KEYS[i],t.h.ALIAS,t.prompts[i],path,deadline,
                                   gate if i>=2 else None)
    try:
        for i in range(2):
            ret=request(i)
            summary["warmups"].append(ret)
            check(ret["ok"],"warmup")
        with sampling(t,base,root,port,deadline) as metrics:
            with ThreadPoolExecutor(max_workers=32) as pool:
                tasks=[pool.submit(request,i) for i in range(2,34)]
                try:
                    if metrics is not None:
                        metrics.start()
                    gate.wait(timeout=min(30,deadline.remaining()))
                    if metrics is None:
                        while not all(job.done() for job in tasks):
                            t.cap.watch(port,root,"during")
                            time.sleep(1)
                    summary["measured"]=[job.result() for job in tasks]
                finally:
                    gate.abort()
                    if metrics is not None:
                        metrics.finish()
        check(all(x["ok"] for x in summary["measured"]),"failed requests")
    except BaseException as e:
        summary["error"]=type(e).__name__
        raise
    finally:
        save(path/"CLIENT_RESULT.json",summary)

def label(k):
    return f"tw174-long{k}-"+HERE.name.split(".")[-1].lower()


def serve(t,plan,key,meta):
    owner=t.h.owner_dir()
    scope,now,left=lease.live(t,owner)
    check(owner.parent==HERE.parent and owner.name.startswith(label(t.k)+".")
          and scope==meta and left>LIMIT[t.k]+300,"admission")
    root=owner/"candidate"
    root.mkdir(mode=0o700)
    port=t.h.open_port()
    entry,env=spec(t,plan,root,port,key,meta)
    save(root/"ENTRY_PLAN.json",entry)
    def execute():
        check(lease.live(t,owner)[0]==meta and spec(t,plan,root,port,key,meta)==(entry,env),"deployment")
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        print("long-ready",t.k,owner.name,flush=True)
        collect(t,root,port,now+LIMIT[t.k],tag(entry))
    runner.serve(t,root,entry["argv"],env,port,execute)
    check(spec(t,plan,root,port,key,meta)==(entry,env),"changed")
    print("DIAGNOSTIC_TREE",runner.tree(root),flush=True)


def open_run(t,plan,key,meta):
    owner,=HERE.parent.glob(label(t.k)+".*")
    score.qa.closed(owner)
    check(lease.closed(t,owner)==meta and owner.resolve()==owner and not (owner/"native").exists(),"owner")
    path=owner/"candidate"
    log=owner/"stdout.log"
    check((owner/"SHA256SUMS").read_text().splitlines().count(digest(log)+"  stdout.log")==1 and
          log.read_text().splitlines().count("DIAGNOSTIC_TREE "+runner.tree(path))==1,"tree")
    entry=read(path/"ENTRY_PLAN.json")
    check(entry==spec(t,plan,path,entry["port"],key,meta)[0] and
          read(path/"cleanup.json")==dict(pid=read(path/"pid.json")["pid"],server_exit=0),"entry")
    result=read(path/"client/CLIENT_RESULT.json")
    check(result["diagnostic_only"] and result["intent"]=="free-numerical"
          and result["binding"]==tag(entry),"binding")
    return path,entry


def check_coverage(proof,hits,stats):
    check(proof["projection_rows"]==hits and len(hits)>0 and proof["mixed_events"]==stats["mixed_steps"]
          and proof["input_checks"]==proof["output_checks"]==756*len(hits),"coverage")
    return dict(projection_steps=len(hits),direct_exercised=proof["direct_calls"]>0,
                geometry=stats["geometry_sha256"])


def audit(t,plan,key,meta):
    root,entry=open_run(t,plan,key,meta)
    proof=ranks173.workers(root,t.k,entry["plugins"])
    # Use the S157 transport and pressure checks. Its legacy B-only site
    # inspection understands 0.1 only. The unified worker audit above is mandatory.
    stats,rows=score.readback(t,root,"verify")
    log="\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    g=t.cap.geometry(log,32*t.k*1024-stats["apc_hit_tokens"])
    hits,steps=score.qa.timeline(log,g)
    coverage=check_coverage(proof,hits,steps)
    baseline,native=score.historical(t,"A")
    prior,old=score.historical(t,"B")
    check(stats["warm_apc"]==baseline["warm_apc"]==prior["warm_apc"],"warmups")
    return dict(profile=t.k,owner=root.parent.name,entry=tag(entry),client=stats["client_sha256"],
                manifest=digest(root.parent/"SHA256SUMS"),wheel=WHEEL,common=plan["common"],
                proof=proof,coverage=coverage,apc_hit_tokens=stats["apc_hit_tokens"],peak=stats["peak_http"],
                native=baseline["owner"],vs_native=score.qa.compare_streams(t.h.KEYS,native,rows),
                previous=prior["owner"],vs_previous=score.qa.compare_streams(t.h.KEYS,old,rows),
                formal=False,lossless=False,diagnostic_only=True)


def main(action,d,k,key):
    check(HERE.parent.name=="continuation-48h-20261224T090302Z.xcQBvQAK"
          and HERE.name.startswith("tw174-check.") and digest(HERE/"launch.sha256")==key,"source")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=HERE,check=True)
    t=score.context(d,k)
    plan=stage160.bound(t,d/"tw160-preflight.SNAKLqFd")
    window,meta=lease.bound(d.parent,HERE.parent)
    if action=="audit":
        result=audit(t,plan,key,meta)
    else:
        left=lease.remaining(window,time.clock_gettime(time.CLOCK_BOOTTIME),time.time(),
                             Path("/proc/sys/kernel/random/boot_id").read_text().strip(),os.getuid())
        check(left>LIMIT[k]+400,"lease")
        if action=="run":
            serve(t,plan,key,meta)
            return
        check(action=="preflight","command")
        trial=spec(t,plan,Path("/plan/candidate"),1,key,meta)[0]
        result=dict(profile=k,label=label(k),common=trial["common"],release=trial["release"],
                    requests=len(t.prompts),arm=trial["arm"],formal=False,eligible=False)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    os.umask(0o077)
    act,archive,num,key=sys.argv[1:]
    main(act,Path(archive),int(num),key)
