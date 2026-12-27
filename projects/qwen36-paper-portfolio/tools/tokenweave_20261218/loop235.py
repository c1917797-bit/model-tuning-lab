"""Loopback comparator for request-body arrival. Does not run any model code."""
from hashlib import sha256
import json
from pathlib import Path
import socket
import subprocess as sp
import sys
import time


def serve():
    import uvicorn
    from starlette.requests import Request
    order=[]
    async def app(scope,receive,send):
        request=Request(scope,receive)
        assert request.url.path=="/v1/completions" and request.method=="POST"
        body=await request.body()
        rank=len(order)%32
        order.append(sha256(body).hexdigest())
        obj=json.loads(body)
        assert len(obj["prompt"])==65536
        await send(dict(type="http.response.start",status=200,headers=[]))
        await send(dict(type="http.response.body",body=json.dumps([order[-1],rank]).encode()))
    sock=socket.socket()
    sock.bind(("127.0.0.1",0))
    sock.listen(128)
    class Server(uvicorn.Server):
        async def startup(self,*a,**kw):
            await super().startup(*a,**kw)
            print(sock.getsockname()[1],flush=True)
    Server(uvicorn.Config(app,loop="uvloop",http="httptools",log_level="error",
                          access_log=False,lifespan="off")).run(sockets=[sock])


def sample(sender,port,bodies):
    keys=range(len(bodies))
    t=sender(port,keys,None)
    t.request={i:(body,20) for i,body in enumerate(bodies)}
    try:
        begin=time.monotonic_ns()
        t.send()
        sent=time.monotonic_ns()-begin
        ranks=[]
        for i in keys:
            with t.conns[i].getresponse() as r:
                assert r.status==200
                h,rank=json.loads(r.read())
                assert h==sha256(bodies[i]).hexdigest()
                ranks.append(rank)
        assert sorted(ranks)==list(keys)
        return dict(write_ns=sent,ranks=ranks,moved=sum(i!=j for i,j in enumerate(ranks)))
    finally:
        t.close()


def run(image,root):
    from burst230 import Burst
    from split234 import Split
    from bound235 import Bounded
    files=[root/f"request-{i:02}"/"request.json" for i in range(32)]
    bodies=[p.read_bytes() for p in files]
    for path,body in zip(files,bodies,strict=True):
        assert sha256(body).hexdigest()==json.loads((path.parent/"receipt.json").read_bytes())["request_sha256"]
    modes=[Burst,Split,Bounded]
    p=sp.Popen([image,"-B",str(Path(__file__).resolve()),"serve"],stdout=sp.PIPE,text=True)
    try:
        port=int(p.stdout.readline())
        data={m.__name__:[] for m in modes}
        for j in range(12):
            i=j%3
            seq=modes[i:]+modes[:i]
            for mode in seq if j<6 else seq[::-1]:
                data[mode.__name__].append(sample(mode,port,bodies))
        print(json.dumps(data,sort_keys=True))
    finally:
        if p.poll() is None:
            p.terminate()
        assert p.wait(timeout=20) in (0,-15)


if __name__=="__main__":
    if sys.argv[1]=="serve":
        serve()
    else:
        run(*map(Path,sys.argv[1:]))
