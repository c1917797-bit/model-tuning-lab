"""Collect paired HTTP data after independent qualification. No admission or service startup here."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import threading
import time
import os

import lease169 as lease
from stage160 import bound, BIND, verify_stage
from plan160 import score, check, digest, read, save, input_path, wheel, profile

def qualification(t,folder,proof,expected_sha):
    """The calling scheduler supplies a pinned qualification. Never create one from a plan."""
    plan=bound(t,folder)
    check(proof.is_file() and proof.resolve()==proof and digest(proof)==expected_sha,"qualification")
    data=t.wire.qualification(proof,input_path(t),folder/str(t.k)/"runtime.json")
    if getattr(t,"unified",False) is True:
        import deploy183 as delivery
        plan=delivery.convert(t,plan)
        source,expected=delivery.wheel(t),delivery.WHEEL
    else:
        source,expected=wheel(t),score.WHEELS[t.k]
    check(t.wire.verify_ref(data["candidate_source"])==source
          and data["candidate_source"]["sha256"]==expected,"wheel binding")
    evidence=t.wire.verify_ref(data["independent_evidence"])
    check(evidence not in (proof,wheel(t),source,input_path(t)) and
          evidence.name not in ("plan.json","runtime.json","CLIENT_RESULT.json"),"independent proof")
    return plan

@contextmanager
def sampling(t,base,root,port,deadline):
    if t.k==32:
        with t.wire.Metrics(base,root/"client",1.0,deadline) as metrics:
            metrics.sample("before")
            yield metrics
            metrics.sample("after")
    else:
        t.cap.watch(port,root,"before")
        yield None
        time.sleep(1)
        t.cap.watch(port,root,"after")

def collect(t,root,port,until,slot,proof_sha):
    """Use installed request_case and the S26/S53 metrics cadence with a common clock."""
    path=root/"client"
    path.mkdir(mode=0o700)
    base=f"http://127.0.0.1:{port}"
    deadline=t.wire.Deadline(until,780 if t.k==32 else 1500)
    summary=dict(schema="qwen38.c32.client-result/v1",arm=root.name,intent="paired",
                 round_id=slot["round"],binding=slot["common"],qualification=proof_sha,
                 diagnostic_only=False,concurrency=32,warmups=[],measured=[],error=None)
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

def capture(t,folder,proof,proof_sha,slot,root,port,until,env):
    plan=qualification(t,folder,proof,proof_sha)
    check(slot in plan["slots"] and root.name==("native" if slot["arm"]=="A" else "candidate")
          and root.parent.name.startswith("tw-"+slot["key"]+"."),"MAIN")
    scope,now,left=lease.live(t,root.parent)
    entry=read(root/"ENTRY_PLAN.json")
    if getattr(t,"unified",False) is True:
        import deploy183 as delivery
        stage_check=delivery.verify_stage
        stamp=delivery.tag(plan)
    else:
        stage_check=verify_stage
        stamp=BIND[t.k]
    check(entry["slot"]==slot and entry["plan"]==stamp and entry["port"]==port
          and entry["qualification"]==proof_sha and entry["profiling"] is False
          and entry["argv"][entry["argv"].index("--port")+1]==str(port)
          and profile(entry["argv"],t.k)==plan["runtime"]["common_server"]
          and entry["environment_sha"]==score.q.sha_env(env),"wrong environment")
    stage_check(t,root,slot["arm"],env)
    check(entry["main"]==scope and now<until<=now+left-100,"stop bound")
    os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
    collect(t,root,port,until,slot,proof_sha)
