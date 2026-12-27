"""vLLM --middleware for an isolated, single-tenant multi-prompt evaluation service.

Use the stock single-engine command stream. No dev routes, prompt logging,
scheduler replacement, model hooks or reference data. Do not mount on a
shared server. The scheduling pause is global to the private service.
"""
import asyncio
from hashlib import sha256
import json
import os
import re
import time


def require(test,reason):
    if not test:
        raise RuntimeError(reason)


async def finish(task):
    if not task.done():
        task.cancel()
    await asyncio.gather(task,return_exceptions=True)


async def admit(engine,downstream,keys,timeout=35):
    """Observe the registered IDs, then await a later engine command before resume."""
    proc=engine.output_processor
    core=engine.engine_core
    require(len(keys)==len(set(keys)) and 0<len(keys)<=32,"packet")
    require(not proc.external_req_ids and not proc.request_states,"other work")
    require(not await engine.is_paused(),"already paused")
    start=time.monotonic_ns()
    task=None
    ok=False
    try:
        try:
            async with asyncio.timeout(timeout):
                await core.pause_scheduler_async(mode="keep",clear_cache=False)
                task=asyncio.create_task(downstream())
                while len(proc.external_req_ids)<len(keys):
                    require(not task.done(),"downstream exited before submission")
                    # An event loop yield, not a time threshold for admitting a batch.
                    await asyncio.sleep(0)
                table=proc.external_req_ids
                require(tuple(table)==keys and all(len(table[k])==1 for k in keys),"unexpected ids")
                internal=[table[k][0] for k in keys]
                require(list(proc.request_states)==internal and len(set(internal))==len(keys),
                        "unexpected request states")
                # The pinned v0.30 single-core client registers an ID, calls
                # send_multipart(ADD) in the same coroutine, then first yields.
                # This utility message follows the ADDs on that same socket.
                require(await engine.is_paused(),"scheduler resumed early")
                require(not task.done() and list(proc.request_states)==internal and
                        tuple(table)==keys,"batch changed")
                fence=time.monotonic_ns()
                ok=True
        finally:
            # Even a failed or cancelled ADD must not leave the private engine paused.
            release=asyncio.create_task(core.resume_scheduler_async())
            try:
                await asyncio.shield(release)
            except asyncio.CancelledError:
                await release
                raise
        require(ok,"no fence")
        return task,dict(count=len(keys),begin=start,fence=fence,end=time.monotonic_ns())
    except BaseException:
        if task is not None:
            await finish(task)
        raise


class Batch:
    """One HTTP request containing a list of token sequences, greedy n=1 only."""
    def __init__(self,app):
        self.app=app
        self.busy=False
        require(os.getenv("VLLM_SERVER_DEV_MODE","0")=="0","developer mode")
        require(os.getenv("WEAVE_PRIVATE_BATCH_SERVICE")=="1","requires private evaluation service")

    async def __call__(self,scope,receive,send):
        if scope["type"]!="http" or scope["path"]!="/v1/completions":
            return await self.app(scope,receive,send)
        require(not self.busy and scope["method"]=="POST","dedicated service only")
        self.busy=True
        try:
            await self.packet(scope,receive,send)
        finally:
            self.busy=False

    async def packet(self,scope,receive,send):
        rid,=[v.decode("ascii") for k,v in scope["headers"] if k.lower()==b"x-request-id"]
        require(re.fullmatch(r"[a-zA-Z0-9._-]{1,120}",rid),"request id")
        buf=bytearray()
        while True:
            msg=await receive()
            require(msg["type"]=="http.request","disconnect")
            buf.extend(msg.get("body",b""))
            require(len(buf)<=16*1024**2,"body limit")
            if not msg.get("more_body",False):
                break
        raw=bytes(buf)
        body=json.loads(raw)
        prompts=body.get("prompt")
        require(body.get("n",1)==1 and body.get("stream",False) is False and
                isinstance(prompts,list) and 1<=len(prompts)<=32 and
                all(isinstance(p,list) and p for p in prompts),"packet contract")
        once=True
        async def replay():
            nonlocal once
            if once:
                once=False
                return dict(type="http.request",body=raw,more_body=False)
            return await receive()
        keys=tuple(f"cmpl-{rid}-{i}" for i in range(len(prompts)))
        engine=scope["app"].state.engine_client
        task,meta=await admit(engine,lambda:self.app(scope,replay,send),keys)
        try:
            print("cohort281 "+json.dumps(dict(meta,request=sha256(raw).hexdigest(),
                  rid=sha256(rid.encode("ascii")).hexdigest(),pid=os.getpid()),sort_keys=True),flush=True)
            await task
        finally:
            await finish(task)
