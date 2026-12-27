"""Prioritize prompt ingestion over scheduling inside a single disposable QA service."""
import json
import os
from pathlib import Path
import time

CPU=30


def check(ok,label):
    if not ok:
        raise RuntimeError(label)


def info(path):
    s=(path/"stat").read_text()
    fields=s.rsplit(")",1)[1].split()
    check(path.stat().st_uid==os.getuid() and fields[0] not in ("X","Z"),"owner or state")
    return int(fields[1]),int(fields[19]),s[s.index("(")+1:s.rindex(")")]


def children(pid):
    ids=set()
    for path in (Path("/proc")/str(pid)/"task").glob("*/children"):
        try:
            ids.update(map(int,path.read_text().split()))
        except FileNotFoundError:
            continue
    return sorted(ids)


def identify(root):
    birth=json.loads((root/"pid.json").read_text())
    pid=birth["pid"]
    top=Path("/proc")/str(pid)
    parent,tick,_=info(top)
    check(parent==os.getpid() and tick==birth["start_ticks"],"not our own server")
    found=[]
    for child in children(pid):
        path=Path("/proc")/str(child)
        p,start,name=info(path)
        if name.startswith("VLLM::EngineCor"):
            check(p==pid and start>=tick,"not direct child")
            found.append((path,start))
    check(len(found)==1,"engine identity")
    path,start=found[0]
    workers=[]
    for sub in children(int(path.name)):
        w=Path("/proc")/str(sub)
        pp,t,name=info(w)
        if name.startswith("VLLM::Worker"):
            check(pp==int(path.name) and t>=start,"worker identity")
            workers.append((sub,t))
    check(len(workers)==4,"worker count")
    return path,dict(server=birth,core=int(path.name),start_ticks=start,workers=workers)


def placement(root,collect,*args):
    path,identity=identify(root)
    threads=path/"task"
    initial={}
    for folder in threads.iterdir():
        tick=info(folder)[1]
        mask=sorted(os.sched_getaffinity(int(folder.name)))
        check(CPU in mask and len(mask)>1,"placement availability")
        initial[int(folder.name)]=(tick,mask)
    check(identity["core"] in initial and len(initial)>1,"no receiver threads")
    api=identity["server"]["pid"]
    core=identity["core"]
    incoming=sorted(os.sched_getaffinity(api))
    nice=os.getpriority(os.PRIO_PROCESS,core)
    producer=os.getpriority(os.PRIO_PROCESS,api)
    check(CPU in incoming and len(incoming)>1 and nice==producer and nice<19,"placement constraints")
    check(identify(root)==(path,identity),"service identity changed")
    os.sched_setaffinity(api,{CPU})
    for tid,(tick,mask) in initial.items():
        check(info(threads/str(tid))[1]==tick and info(path)[1]==identity["start_ticks"],"task identity")
        os.sched_setaffinity(tid,{CPU})
    check(identify(root)==(path,identity),"engine identity changed")
    os.setpriority(os.PRIO_PROCESS,core,19)
    def observed():
        check(identify(root)==(path,identity),"service identity changed")
        tids=sorted(int(p.name) for p in threads.iterdir())
        check(all(os.sched_getaffinity(tid)=={CPU} for tid in tids),"unplaced thread")
        check(os.sched_getaffinity(api)=={CPU} and os.getpriority(os.PRIO_PROCESS,core)==19 and
              os.getpriority(os.PRIO_PROCESS,api)==producer,"consumer priority")
        return dict(tids=tids,ts=time.monotonic_ns(),api=api,api_nice=producer,engine_nice=19)
    before=observed()
    result=collect(*args)
    after=observed()
    with (root.parent/"placement.json").open("x") as out:
        json.dump(dict(identity=identity,initial=initial,api_initial=incoming,initial_nice=nice,cpu=CPU,before=before,after=after),out,sort_keys=True)
    # This server is dedicated to one arm and exits immediately after the final response.
    return result
