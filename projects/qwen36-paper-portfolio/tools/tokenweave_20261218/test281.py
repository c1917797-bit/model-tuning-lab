from asyncio import Event
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cohort281 as c
import derive281
import ingress281


class MockEngine:
    def __init__(self):
        self.engine_core=self
        self.output_processor=SimpleNamespace(external_req_ids={},request_states={})
        self.wait=Event()
        self.pending=[]
        self.received=[]
        self.paused=False
        self.probes=0
        self.releases=0

    async def pause_scheduler_async(self,mode,clear_cache):
        assert mode=="keep" and clear_cache is False
        self.paused=True

    async def is_paused(self):
        if self.paused:
            self.probes+=1
            self.received.extend(self.pending)
            self.pending=[]
            await asyncio.sleep(0)
        return self.paused

    async def resume_scheduler_async(self):
        self.releases+=1
        self.paused=False
        self.wait.set()

    def register(self,rid):
        key=rid+"-tag"
        self.output_processor.external_req_ids[rid]=[key]
        self.output_processor.request_states[key]=object()
        self.pending.append(key)


class Ingress(unittest.IsolatedAsyncioTestCase):
    async def test_stock_packet(self):
        engine=MockEngine()
        body=json.dumps(dict(prompt=[[1],[2]])).encode()
        split=[body[:2],body[2:]]
        count=[]
        async def receive():
            return dict(type="http.request",body=split.pop(0),more_body=bool(split))
        async def app(scope,read,send):
            count.append((await read())["body"])
            for i in range(2):
                engine.register(f"cmpl-r-{i}")
                await asyncio.sleep(0)
            await engine.wait.wait()
            count.append(len(engine.received))
        scope=dict(type="http",method="POST",path="/v1/completions",
                   app=SimpleNamespace(state=SimpleNamespace(engine_client=engine)),
                   headers=[(b"x-request-id",b"r")])
        with patch.dict(os.environ,WEAVE_PRIVATE_BATCH_SERVICE="1",VLLM_SERVER_DEV_MODE="0"):
            middleware=c.Batch(app)
            # The Windows monotonic clock can repeat a tick in this simulated exchange.
            ticks=iter((100,200,300))
            with patch.object(c,"time",SimpleNamespace(monotonic_ns=ticks.__next__)), \
                 patch("builtins.print") as event:
                await middleware(scope,receive,None)
                proof=json.loads(event.call_args.args[0].removeprefix("cohort281 "))
        self.assertEqual(proof["count"],2)
        self.assertEqual((proof["begin"],proof["fence"],proof["end"]),(100,200,300))
        self.assertEqual(count,[body,2])
        self.assertEqual((engine.probes,engine.releases),(1,1))
        self.assertFalse(middleware.busy)

    async def test_partial_and_reordered(self):
        for key in ("missing","wrong","reversed","crash"):
            engine=MockEngine()
            async def submit():
                if key=="crash":
                    raise RuntimeError("simulate broken add")
                if key=="reversed":
                    engine.register("b")
                    engine.register("a")
                else:
                    engine.register("a")
                    if key=="wrong":
                        engine.register("c")
                await engine.wait.wait()
            with self.assertRaises((TimeoutError,RuntimeError)):
                await c.admit(engine,submit,("a","b"),.05)
            self.assertFalse(engine.paused)
            self.assertEqual(engine.releases,1)

    async def test_cancel(self):
        engine=MockEngine()
        started=Event()
        async def submit():
            started.set()
            await engine.wait.wait()
        job=asyncio.create_task(c.admit(engine,submit,("a",)))
        await started.wait()
        job.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await job
        self.assertFalse(engine.paused)
        self.assertEqual(engine.releases,1)

    async def test_existing_work_and_unowned_pause(self):
        for paused in (False,True):
            engine=MockEngine()
            engine.paused=paused
            if not paused:
                engine.register("unrelated")
            with self.assertRaises(RuntimeError):
                await c.admit(engine,None,("a",))
            self.assertEqual(engine.releases,0)
            self.assertEqual(engine.paused,paused)

    def test_derivation(self):
        base=Path(__file__).with_name("control277.py").read_text(encoding="utf-8")
        for k,idx,num in ((32,14,281),(64,17,282)):
            text=derive281.render(base,k,num)
            self.assertIn(f"prior({k},{idx})",text)
            self.assertIn("orig=host.OLD/ref",text)
            self.assertIn("added_env=transport.EXTRA",text)
            self.assertIn("not rec[\"eligible_rows\"]",text)
            self.assertNotIn("DEV_MODE",text)
        self.assertEqual(ingress281.shape([{"prefill":[[5,8000,0,0],[6,7995,1,2],[8,8000,1,2]]}]),[8002])

    def test_dev_mode(self):
        with patch.dict(os.environ,WEAVE_PRIVATE_BATCH_SERVICE="1",VLLM_SERVER_DEV_MODE="1"):
            with self.assertRaises(RuntimeError):
                c.Batch(None)


if __name__=="__main__":
    unittest.main()
