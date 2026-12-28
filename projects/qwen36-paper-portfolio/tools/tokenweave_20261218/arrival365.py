"""Measure long-prompt burst formation under the unchanged HTTP release protocol.

Uses only request bodies, never model outputs or an NPU. No model replies are
generated. The local receiver reports counters and times, not prompt data.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess as sp
import sys
import time
from threading import Barrier
from urllib.request import build_opener, ProxyHandler, Request


def result(group):
    start, body, ready = zip(*group, strict=True)
    return dict(entered_before_first_ready=sum(t <= min(ready) for t in start),
                started_before_complete=sum(t <= min(body) for t in start),
                elapsed_us=(max(ready)-min(start))//1000,
                ready_spread_us=(max(ready)-min(ready))//1000,
                first_gap_us=(sorted(ready)[1]-min(ready))//1000,
                all_entered_margin_us=(min(ready)-max(start))//1000)


def receiver():
    import socket
    import uvicorn
    async def app(scope, receive, send):
        started=time.monotonic_ns()
        assert scope["path"]=="/v1/completions" and scope["method"]=="POST"
        chunks=[]
        while True:
            msg=await receive()
            assert msg["type"]=="http.request"
            chunks.append(msg["body"])
            if not msg.get("more_body"):break
        end=time.monotonic_ns()
        data=b"".join(chunks)
        n=len(json.loads(data)["prompt"])
        parsed=time.monotonic_ns()
        resp=[sha256(data).hexdigest(),n,started,end,parsed]
        await send(dict(type="http.response.start",status=200,headers=[]))
        await send(dict(type="http.response.body",body=json.dumps(resp).encode()))
    sock=socket.socket()
    sock.bind(("127.0.0.1",0))
    sock.listen(128)
    class Server(uvicorn.Server):
        async def startup(self,*a,**kw):
            await super().startup(*a,**kw)
            print(sock.getsockname()[1],flush=True)
    Server(uvicorn.Config(app,loop="uvloop",http="httptools",log_level="error",
                          access_log=False,lifespan="off")).run(sockets=[sock])


def batch(port, prompts):
    gate=Barrier(33,timeout=12)
    def submit(pair):
        data,expected=pair
        req=Request(f"http://127.0.0.1:{port}/v1/completions",data=data,method="POST",
                    headers={"Content-Type":"application/json","Accept":"text/event-stream"})
        client=build_opener(ProxyHandler({}))
        gate.wait()
        with client.open(req,timeout=15) as reply:
            assert reply.status==200
            sig,length,*stamp=json.loads(reply.read())
        assert (sig,length)==expected and stamp==sorted(stamp)
        return stamp
    with ThreadPoolExecutor(max_workers=32) as pool:
        jobs=[pool.submit(submit,p) for p in prompts]
        gate.wait()
        return [f.result() for f in jobs]


def main(image,a,b):
    batches={}
    for k,path in ((32,a),(64,b)):
        rows=[]
        for i in range(32):
            d=Path(path)/f"request-{i:02}"
            raw=(d/"request.json").read_bytes()
            sig=sha256(raw).hexdigest()
            assert sig==json.loads((d/"receipt.json").read_bytes())["request_sha256"]
            rows.append((raw,(sig,k*1024)))
        batches[k]=rows
    server=sp.Popen([image,"-B",str(Path(__file__).resolve()),"serve"],stdout=sp.PIPE,text=True)
    try:
        port=int(server.stdout.readline())
        sample={32:[],64:[]}
        for j in range(12):
            for k in ((32,64) if j%2==0 else (64,32)):
                rows=batch(port,batches[k])
                with open(f"enter-{k}-{j:02}.json","x") as f:print(json.dumps(rows),file=f)
                sample[k].append(result(rows))
        print(json.dumps(sample,sort_keys=True))
    finally:
        if server.poll() is None:server.terminate()
        assert server.wait(timeout=20) in (0,-15)


if __name__=="__main__":
    if sys.argv[1]=="serve":receiver()
    else:main(*sys.argv[1:])
