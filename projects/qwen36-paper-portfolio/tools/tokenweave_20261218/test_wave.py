"""Synthetic event-loop and receipt tests. No vLLM imports, network or devices."""
import asyncio
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import audit_wave as audit
import tw_wave as wave
import wave_entry as entry


def request(i):
    return NS(request_id=str(i),priority=0,resumable=False,abort_immediately=False,
              session_id=None,sampling_params=NS(n=1),pooling_params=None,lora_request=None,
              mm_features=[],prompt_embeds=None,prompt_token_ids=[i]*(1+i))


class WindowTests(unittest.IsolatedAsyncioTestCase):
    async def test_dispatch_does_not_wait_for_send(self):
        class AsyncMPClient:
            pass
        class Scheduler:
            def __init__(self):
                self.requests = {}
            def add_request(self,request):
                self.requests[request.request_id] = request
        class API:
            engine_core = AsyncMPClient()
            output_processor = NS(has_request=lambda _:False)
            vllm_config = NS(scheduler_config=NS(max_num_seqs=5))
            async def _add_request(self,req,p,parent,i,q):
                submitted.append(req.request_id)
                scheduler.add_request(req)
                if len(submitted)==1:
                    await pause.wait()
                return q
        pause = asyncio.Event()
        api_log,core_log,submitted = [],[],[]
        wave.install_api(API,api_log.append)
        wave.install_scheduler(Scheduler,core_log.append)
        scheduler,client = Scheduler(),API()
        requests = sorted([request(i) for i in range(5)],key=lambda r:wave.content(r.prompt_token_ids))
        order = [4,2,0,1,3]
        jobs = [asyncio.create_task(client._add_request(requests[i],None,None,0,i)) for i in order]
        for _ in range(6):
            await asyncio.sleep(0)
        self.assertEqual(submitted,[r.request_id for r in requests])
        self.assertTrue(all(job.done() for job in jobs if job is not jobs[2]))
        self.assertFalse(jobs[2].done())
        self.assertEqual([x["rid"] for x in core_log],list(map(wave.identity,requests)))
        pause.set()
        self.assertEqual(await asyncio.gather(*jobs),order)
        # Windows monotonic_ns can quantize several callbacks to the same tick.
        # Assert the independent call order from the underlying scheduler.
        positions = {x["rid"]:x["order"] for x in api_log}
        self.assertEqual([positions[x["rid"]] for x in core_log],list(range(5)))
        self.assertTrue(all(x["priority"]==0 for x in core_log))

    async def test_ties_and_partial_deadline(self):
        gate = wave.Window(8,wait_ms=120)
        tasks = [gate.enter(k) for k in ("b","a","a")]
        results = await asyncio.wait_for(asyncio.gather(*tasks),1)
        self.assertEqual([x["order"] for x in results],[2,0,1])
        self.assertTrue(all(x["reason"]=="deadline" for x in results))
        lone = await asyncio.wait_for(gate.enter("single"),1)
        self.assertEqual((lone["wave"],lone["size"],lone["reason"]),(2,1,"deadline"))
        self.assertFalse(gate.pending)
        self.assertIsNone(gate.timer)

    async def test_cancel_does_not_poison_next_arrival(self):
        gate = wave.Window(2,wait_ms=500)
        pending = asyncio.create_task(gate.enter("withdraw"))
        await asyncio.sleep(0)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertIsNone(gate.timer)
        a,b = await asyncio.gather(gate.enter("z"),gate.enter("b"))
        self.assertEqual((a["order"],b["order"]),(1,0))
        self.assertEqual(a["reason"],"capacity")

    async def test_capacity_starts_another_window(self):
        gate = wave.Window(3,wait_ms=150)
        result = await asyncio.gather(*(gate.enter(k) for k in "badce"))
        self.assertEqual([r["wave"] for r in result],[1,1,1,2,2])
        self.assertEqual([r["order"] for r in result],[1,0,2,0,1])


def receipts(widths):
    api,core,cases = [],[],{}
    step = 10**9
    for group,n in enumerate([1,1]+widths,1):
        for i in range(n):
            key = f"{group:02}-{i:02}"
            rid = "id-"+key
            t = group*step
            ready = t+wave.WAIT_MS*10**6
            dispatch = ready+1+i
            api.append(dict(key=key,rid=rid,priority=0,visible=t+n-1-i,arrival=n-1-i,
                            dispatch=dispatch,sent=dispatch+10,ready=ready,size=n,capacity=32,
                            wave=group,order=i,reason="capacity" if n==32 else "deadline"))
            core.append(dict(rid=rid,priority=0,tokens=32768,queued=dispatch+9))
            cases[key] = dict(submit=t-1,first=dispatch+100,end=dispatch+200)
    return api,core,cases,32768


class CheckTests(unittest.TestCase):
    def test_partial_is_distinct(self):
        for sizes in ([32],[3,29],[16,8,8]):
            vals = receipts(sizes)
            _,_,info = audit.validate(*vals)
            self.assertEqual(info["complete_single_wave"],sizes==[32])
            self.assertEqual(info["measured_waves"],sizes)
            self.assertGreater(info["moved_in_api"],0)

    def test_invalid_order_key_or_priority(self):
        good = receipts([32])
        for table,key,bad in ((1,"priority",1),(1,"rid","bad"),(0,"order",30),(0,"key","bad"),
                              (1,"queued",1),(0,"wave",5)):
            vals = deepcopy(good)
            vals[table][4][key] = bad
            with self.assertRaises(ValueError):
                audit.validate(*vals)

    def test_scope_and_digest(self):
        req = request(37)
        self.assertEqual(wave.content(req.prompt_token_ids),audit.observed.token_hash(req.prompt_token_ids))
        self.assertTrue(wave.eligible(req,None))
        self.assertFalse(wave.eligible(req,object()))
        for name,value in (("session_id","session"),("priority",1),("resumable",True),
                           ("abort_immediately",True),("prompt_token_ids",None)):
            req = request(37)
            setattr(req,name,value)
            self.assertFalse(wave.eligible(req,None))

    def test_symmetric_deployment(self):
        src = entry.HERE/"mp_run.py"
        if not src.is_file():
            src = entry.HERE.parent/"mixed_q38_20261218"/"mp_run.py"
        mp = entry.q64.load(src,entry.q64.MP)
        mp.HERE = entry.HERE
        h = NS(sha=entry.digest,check=entry.check,BASE="base",EXEC=entry.HERE)
        h.command = lambda *a: ["--port","1"]
        for role in ("Aobs","Bobs"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)/role
                root.mkdir()
                (root.parent/"window.json").write_text("{}")
                ctx = NS(h=h,mp=mp,length=32768,original=[],pins={},env_sha="env",
                         baseline="old",scope=root.parent)
                plan,files = entry.expected(ctx,root,role,1)
                env,pins = mp.stage(h,root,plan["spec"])
                entry.q64.check_site(root,files)
                self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
                self.assertEqual("Q38_WEAVE_MODE" in env,role=="Bobs")
                self.assertNotIn("Q38_LAYOUT",env)
                self.assertEqual(plan["launcher_sha"],entry.digest(entry.__file__))
                self.assertEqual(env["Q38_WAVE"],str(root/"q38_wave"))


if __name__=="__main__":
    unittest.main()
