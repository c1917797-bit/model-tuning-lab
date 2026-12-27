"""Offline HTTP receiver test using the exact frozen JSON requests. No model or devices."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import socket
import subprocess as sp
import sys
import time
from urllib.request import Request as Post
from overlap267 import Overlap,verify,check


def serve():
    import uvicorn
    from starlette.requests import Request
    order=[]
    async def app(scope,receive,send):
        request=Request(scope,receive)
        check(request.url.path=="/v1/completions" and request.method=="POST","endpoint")
        first=None
        parts=[]
        async for part in request.stream():
            if part:
                if first is None:
                    first=time.monotonic_ns()
                parts.append(part)
        complete=time.monotonic_ns()
        body=b"".join(parts)
        stamp=sha256(body).hexdigest()
        rank=len(order)%32
        order.append(stamp)
        size=len(json.loads(body)["prompt"])
        payload=[stamp,rank,size,first,complete,len(parts)]
        await send(dict(type="http.response.start",status=200,headers=[]))
        await send(dict(type="http.response.body",body=json.dumps(payload).encode()))
    sock=socket.socket()
    sock.bind(("127.0.0.1",0))
    sock.listen(128)
    class Server(uvicorn.Server):
        async def startup(self,*a,**kw):
            await super().startup(*a,**kw)
            print(sock.getsockname()[1],flush=True)
    Server(uvicorn.Config(app,loop="uvloop",http="httptools",log_level="error",
                          access_log=False,lifespan="off")).run(sockets=[sock])


def sample(port,bodies,k,directory):
    keys=list(range(len(bodies)))
    transport=Overlap(port,keys,None)
    def submit(i):
        transport.thread.key=i
        body=bodies[i]
        req=Post(f"http://127.0.0.1:{port}/v1/completions",data=body,method="POST")
        begin=time.monotonic_ns()
        with transport.open(req,timeout=20) as r:
            check(r.status==200,"HTTP")
            sig,rank,size,start,end,n=json.loads(r.read())
        check(sig==sha256(body).hexdigest() and size==k*1024,"payload mismatch")
        return dict(key=i,request_sha256=sig,submit_ns=begin,done_ns=time.monotonic_ns(),
                    start=start,complete=end,reads=n,rank=rank)
    try:
        with ThreadPoolExecutor(max_workers=32) as pool:
            release=time.monotonic_ns()
            rows=list(pool.map(submit,keys))
        records=transport.report()
        elapsed=verify(records,keys,rows,release)
        ranks=[r["rank"] for r in rows]
        check(sorted(ranks)==keys,"batch count")
        margin=min(r["complete"] for r in rows)-max(r["start"] for r in rows)
        with directory.open("x") as f:
            json.dump(dict(release=release,traces=records,receipts=rows),f,sort_keys=True)
        return dict(moved=sum(i!=j for i,j in enumerate(ranks)),write_ns=elapsed,
                    margin_ns=margin,sha256=sha256(directory.read_bytes()).hexdigest())
    finally:
        transport.close()


def run(image,a,b):
    batches={}
    for k,root in ((32,a),(64,b)):
        paths=[root/f"request-{i:02}"/"request.json" for i in range(32)]
        bodies=[p.read_bytes() for p in paths]
        for path,body in zip(paths,bodies,strict=True):
            check(sha256(body).hexdigest()==json.loads((path.parent/"receipt.json").read_bytes())["request_sha256"],
                  "source body")
        batches[k]=bodies
    sv=sp.Popen([image,"-B",str(Path(__file__).resolve()),"serve"],stdout=sp.PIPE,text=True)
    try:
        port=int(sv.stdout.readline())
        data={32:[],64:[]}
        for j in range(12):
            for k in ((32,64) if j%2==0 else (64,32)):
                data[k].append(sample(port,batches[k],k,Path(f"wire-{k}-{j:02}.json")))
        print(json.dumps({k:dict(runs=rows,eligible=all(not r["moved"] and r["margin_ns"]>0 for r in rows))
                          for k,rows in data.items()},sort_keys=True))
    finally:
        if sv.poll() is None:
            sv.terminate()
        check(sv.wait(timeout=20) in (0,-15),"receiver cleanup")


if __name__=="__main__":
    if sys.argv[1]=="serve":
        serve()
    else:
        run(*map(Path,sys.argv[1:]))
