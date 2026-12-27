"""Reject single-CPU sender affinity early if it cannot stabilize the HTTP wire."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import threading
import time
from urllib.request import build_opener, ProxyHandler, Request

import loop267
from verify267 import BODIES, digest, read, check


def sample(port,bodies,k):
    poolmask=os.sched_getaffinity(0)
    check(len(poolmask)==1,"client affinity")
    gate=threading.Barrier(33)
    def submit(i):
        check(poolmask==os.sched_getaffinity(0),"child affinity")
        body=bodies[i]
        req=Request(f"http://127.0.0.1:{port}/v1/completions",data=body,
                    headers={"Content-Type":"application/json"},method="POST")
        op=build_opener(ProxyHandler({}))
        gate.wait(30)
        t0=time.monotonic_ns()
        with op.open(req,timeout=30) as reply:
            sig,rank,size,start,end,n=json.loads(reply.read())
            check(reply.status==200 and size==k*1024 and sig==sha256(body).hexdigest(),"body")
        return (threading.get_ident(),t0,start,end,time.monotonic_ns(),rank)
    with ThreadPoolExecutor(max_workers=32) as pool:
        jobs=[pool.submit(submit,i) for i in range(32)]
        before=time.monotonic_ns()
        gate.wait(30)
        data=[j.result() for j in jobs]
    tids,sent,opened,finished,done,ranks=zip(*data,strict=True)
    check(len(set(tids))==32 and sorted(ranks)==list(range(32))
          and all(before<=s<=o<=f<=d for _,s,o,f,d,_ in data),"coverage")
    return dict(order=sorted(range(32),key=ranks.__getitem__),overlap=min(done)>max(sent),
                receiving_overlap=min(finished)>max(opened))


def run(e2e,image):
    batches={}
    for k,(job,pin) in BODIES.items():
        src=e2e/job
        check(digest(src/"SHA256SUMS")==pin,"origin")
        sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=src,check=True)
        paths=[src/"native/client"/f"request-{i:02}"/"request.json" for i in range(32)]
        check(all(digest(p)==read(p.parent/"receipt.json")["request_sha256"] for p in paths),"source")
        batches[k]=[p.read_bytes() for p in paths]
    cpus=os.sched_getaffinity(0)
    check(len(cpus)>1,"affinity")
    sv=sp.Popen([image,"-B",loop267.__file__,"serve"],stdout=sp.PIPE,text=True)
    data={}
    try:
        port=int(sv.stdout.readline())
        os.sched_setaffinity(0,{max(cpus)})
        for k,bodies in batches.items():
            runs=[]
            for _ in range(5):
                row=sample(port,bodies,k)
                runs.append(row)
                if row["order"]!=runs[0]["order"] or not row["overlap"]:
                    break
            data[k]=dict(runs=runs,stable=len(runs)==5 and all(x["order"]==runs[0]["order"] and
                         x["overlap"] for x in runs))
    finally:
        os.sched_setaffinity(0,cpus)
        if sv.poll() is None:
            sv.terminate()
        check(sv.wait(timeout=20) in (0,-15),"receiver")
    print(json.dumps(dict(profiles=data,cpu=max(cpus),model=False,formal=False),sort_keys=True))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
