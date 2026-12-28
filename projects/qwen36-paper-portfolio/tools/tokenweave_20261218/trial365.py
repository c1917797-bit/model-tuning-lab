"""Offline trial of a wheel's actual admission hook under fresh HTTP arrival timing.

Uses the same 33-party barrier and sealed request bodies. There is no model
or device here. The fake engine returns only its intake position.
"""
import json
from hashlib import sha256
from pathlib import Path
import subprocess as sp
import sys
import time
from types import SimpleNamespace as NS
import arrival365


def serve(site):
    import socket
    import uvicorn
    sys.path.insert(0,site)
    from q38_weave import intake
    class AsyncMPClient:
        pass
    class Service:
        engine_core=AsyncMPClient()
        vllm_config=NS(scheduler_config=NS(max_num_batched_tokens=8064,max_num_seqs=32))
        output_processor=NS(has_request=lambda _:False)
        count=0
        async def _add_request(self,request,prompt,parent_req,index,queue):
            self.count+=1
            return self.count-1
    intake.install(Service)
    api=Service()
    async def app(scope,receive,send):
        start=time.monotonic_ns()
        assert scope["path"]=="/v1/completions" and scope["method"]=="POST"
        chunks=[]
        while True:
            msg=await receive()
            assert msg["type"]=="http.request"
            chunks.append(msg["body"])
            if not msg.get("more_body"):break
        end=time.monotonic_ns()
        data=b"".join(chunks)
        item=json.loads(data)
        ids=item["prompt"]
        sig=sha256(data).hexdigest()
        req=NS(request_id=sig,priority=0,resumable=False,abort_immediately=False,
               cache_salt=None,session_id=None,pooling_params=None,lora_request=None,
               mm_features=None,prompt_embeds=None,trace_headers=None,client_index=0,
               data_parallel_rank=None,current_wave=0,prompt_token_ids=ids,
               sampling_params=NS(temperature=item["temperature"],n=item.get("n",1),
                                  max_tokens=item["max_tokens"],ignore_eos=item["ignore_eos"]))
        when=time.monotonic_ns()
        order=await api._add_request(req,None,None,0,None)
        await send(dict(type="http.response.start",status=200,headers=[]))
        # The client requires an increasing timing tuple. Send the ordinal as
        # a monotonically ranked field before the genuine steady-clock times.
        payload=[sig,len(ids),order,start,end,when,time.monotonic_ns()]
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


def run(image,site,a,b):
    batches={}
    orders={}
    for k,path in ((32,a),(64,b)):
        rows=[]
        from array import array
        for i in range(32):
            d=Path(path)/f"request-{i:02}"
            raw=(d/"request.json").read_bytes()
            sig=sha256(raw).hexdigest()
            assert sig==json.loads((d/"receipt.json").read_bytes())["request_sha256"]
            rows.append((raw,(sig,k*1024)))
        digests=[sha256(array('I',json.loads(body)["prompt"])).digest() for body,_ in rows]
        assert len(set(digests))==32 and sys.byteorder=="little"
        batches[k]=rows
        orders[k]=sorted(range(32),key=digests.__getitem__)
    server=sp.Popen([image,"-B",str(Path(__file__).resolve()),"serve",site],stdout=sp.PIPE,text=True)
    try:
        port=int(server.stdout.readline())
        sample={32:[],64:[]}
        for j in range(6):
            for k in ((32,64) if j%2==0 else (64,32)):
                rows=arrival365.batch(port,batches[k])
                assert len(rows)==len(set(r[0] for r in rows))==32
                sent=sorted(range(32),key=lambda i:rows[i][0])
                arrived=sorted(range(32),key=lambda i:rows[i][3])
                with open(f"trial-{k}-{j:02}.json","x") as f:print(json.dumps(rows),file=f)
                sample[k].append(dict(stable=sent==orders[k],
                    moved=sum(i!=j for i,j in zip(sent,arrived)),
                    max_us=max((r[-1]-r[-2])//1000 for r in rows)))
        print(json.dumps(sample,sort_keys=True))
    finally:
        if server.poll() is None:server.terminate()
        assert server.wait(timeout=20) in (0,-15)


if __name__=="__main__":
    if sys.argv[1]=="serve":serve(sys.argv[2])
    else:run(*sys.argv[1:])
