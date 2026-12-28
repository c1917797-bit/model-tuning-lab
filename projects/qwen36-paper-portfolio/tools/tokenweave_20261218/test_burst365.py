"""CPU-only checks of long-burst admission at the AsyncLLM boundary."""
import asyncio
from types import SimpleNamespace as NS
import unittest

import burst365 as burst


def request(name, token=1, **overrides):
    args = dict(request_id=name, prompt_token_ids=[token] * 8, priority=0,
                sampling_params=NS(n=1, temperature=0, max_tokens=512, ignore_eos=True),
                client_index=0, current_wave=0, data_parallel_rank=None, trace_headers=None,
                resumable=False, abort_immediately=False, session_id=None, cache_salt=None,
                pooling_params=None, lora_request=None, mm_features=None, prompt_embeds=None)
    return NS(**(args | overrides))


class AsyncMPClient:
    pass


class FakeLLM:
    def __init__(self, capacity):
        cfg = NS(max_num_seqs=capacity, max_num_batched_tokens=4)
        self.vllm_config = NS(scheduler_config=cfg)
        self.engine_core = AsyncMPClient()
        self.registered = set()
        self.output_processor = NS(has_request=self.registered.__contains__)
        self.sent, self.aborts = [], []
        self.blocked = None
        self.entered = asyncio.Event()

    async def _add_request(self, request, prompt, parent_req, index, queue):
        rid = request.request_id
        self.sent.append(rid)
        self.registered.add(rid)
        if rid == self.blocked:
            self.entered.set()
            await asyncio.Future()
        return rid

    def send(self, req, parent=None):
        return self._add_request(req, None, parent, 0, None)

    async def abort(self, rid, *, internal):
        self.aborts.append((rid, internal))
        self.registered.remove(rid)


burst.install(FakeLLM)


class AdmissionTest(unittest.IsolatedAsyncioTestCase):
    async def submit(self, engine, *reqs):
        done = await asyncio.wait_for(asyncio.gather(*(engine.send(r) for r in reqs)), 3)
        self.assertEqual(done, [r.request_id for r in reqs])

    async def test_complete_wave_is_order_independent_and_keeps_caller_results(self):
        requests = [request(i, i) for i in range(32)]
        expected = sorted(range(32), key=lambda i: burst.content([i] * 8))
        for arrival in (requests, requests[::-1], requests[::2] + requests[1::2]):
            engine = FakeLLM(32)
            await self.submit(engine, *arrival)
            self.assertEqual(engine.sent, expected)
            self.assertEqual(engine._weave_admission.full, 1)
            self.assertFalse(engine._weave_admission.pending)

    async def test_equal_content_keeps_stable_ties(self):
        engine = FakeLLM(4)
        rows = [request(key, value) for key, value in zip("dcba", (3, 5, 3, 5))]
        await self.submit(engine, *rows)
        expected = sorted(rows, key=lambda row: burst.content(row.prompt_token_ids))
        self.assertEqual(engine.sent, [row.request_id for row in expected])

    async def test_partial_times_out_in_fifo_order(self):
        engine = FakeLLM(4)
        engine._weave_admission = gate = burst.Admission(4, gap=.06, limit=.1)
        vals = sorted(range(3), key=lambda i: burst.content([i] * 8), reverse=True)
        await self.submit(engine, *(request(i, i) for i in vals))
        self.assertEqual(engine.sent, vals)
        self.assertEqual((gate.full, gate.partial), (0, 1))
        self.assertFalse(gate.pending)
        self.assertIsNone(gate.timer)

    async def test_limit_is_not_renewed_by_new_arrivals(self):
        gate = burst.Admission(4, gap=.3, limit=.4)
        first = asyncio.create_task(gate.enter("wave", b"b"))
        await asyncio.sleep(0)
        limit = gate.deadline
        self.assertLess(gate.expires, limit)
        second = asyncio.create_task(gate.enter("wave", b"a"))
        await asyncio.sleep(0)
        self.assertEqual(gate.deadline, limit)
        self.assertLessEqual(gate.expires, limit)
        gate.flush()
        await asyncio.wait_for(asyncio.gather(first, second), 1)

    async def test_expired_before_callback_cannot_complete_old_group(self):
        engine = FakeLLM(2)
        engine._weave_admission = gate = burst.Admission(2, gap=.1, limit=.2)
        first = asyncio.create_task(engine.send(request("a")))
        await asyncio.sleep(0)
        gate.expires = gate.loop.time() - .01
        await self.submit(engine, request("b"))
        await asyncio.wait_for(first, 1)
        self.assertEqual((gate.full, gate.partial), (0, 2))
        self.assertEqual(engine.sent, ["a", "b"])

    async def test_group_change_flushes_prior_group_without_cross_sorting(self):
        for changed in (dict(client_index=1), dict(prompt_token_ids=[2] * 9),
                        dict(data_parallel_rank=1), dict(current_wave=1),
                        dict(sampling_params=NS(n=1, temperature=0, max_tokens=2,
                                                ignore_eos=False))):
            with self.subTest(changed=changed):
                engine = FakeLLM(2)
                await self.submit(engine, request("x"), request("y", **changed),
                                  request("z", **changed))
                self.assertEqual(engine.sent, ["x", "y", "z"])
                gate = engine._weave_admission
                self.assertEqual((gate.partial, gate.full), (1, 1))

    async def test_cancel_pending_retains_no_stale_entries(self):
        engine = FakeLLM(2)
        first = asyncio.create_task(engine.send(request("drop")))
        await asyncio.sleep(0)
        self.assertTrue(engine._weave_admission.pending)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertFalse(engine._weave_admission.pending)
        self.assertIsNone(engine._weave_admission.timer)
        await self.submit(engine, request("a"), request("b"))
        self.assertEqual(engine.sent, ["a", "b"])
        self.assertFalse(engine.aborts)

    async def test_cancel_during_permit_does_not_submit_or_leak_ticket(self):
        engine = FakeLLM(2)
        first, second = [asyncio.create_task(engine.send(request(k))) for k in ("x", "y")]
        asyncio.get_running_loop().call_soon(first.cancel)
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(await asyncio.wait_for(second, 1), "y")
        await self.submit(engine, request("next", prompt_token_ids=[1]))
        self.assertEqual(engine.sent, ["y", "next"])
        self.assertFalse(engine.aborts)
        self.assertEqual(engine._weave_admission.waking, 0)

    async def test_cancelled_ticket_does_not_occupy_a_full_group_slot(self):
        engine = FakeLLM(2)
        first = asyncio.create_task(engine.send(request("drop")))
        await asyncio.sleep(0)
        # Queue both entrants before the cancelled coroutine's finally runs.
        vals = sorted((1, 2), key=lambda i: burst.content([i] * 8))
        entrants = [asyncio.create_task(engine.send(request(v, v))) for v in reversed(vals)]
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(asyncio.gather(*entrants), 1)
        gate = engine._weave_admission
        self.assertEqual((gate.full, gate.partial), (1, 0))
        self.assertEqual(engine.sent, vals)
        self.assertFalse(engine.aborts)

    async def test_priority_and_immediate_abort_do_not_wait_for_pending_group(self):
        engine = FakeLLM(2)
        engine._weave_admission = gate = burst.Admission(2, gap=.5, limit=.9)
        first = asyncio.create_task(engine.send(request("first")))
        await asyncio.sleep(0)
        await engine.send(request("urgent", priority=-1))
        await engine.send(request("stop", abort_immediately=True))
        self.assertEqual(engine.sent, ["urgent", "stop"])
        self.assertEqual(len(gate.pending), 1)
        await engine.send(request("second"))
        await asyncio.wait_for(first, 1)
        self.assertEqual(engine.sent, ["urgent", "stop", "first", "second"])
        self.assertEqual((gate.full, gate.partial), (1, 0))

    async def test_cancel_after_native_registration_aborts_only_own_request(self):
        engine = FakeLLM(2)
        engine.blocked = "x"
        first, second = [asyncio.create_task(engine.send(request(k))) for k in ("x", "y")]
        await asyncio.wait_for(engine.entered.wait(), 1)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(await asyncio.wait_for(second, 1), "y")
        self.assertEqual(engine.aborts, [("x", True)])
        self.assertEqual(engine.registered, {"y"})

    async def test_non_target_uses_native_without_creating_gate(self):
        engine = FakeLLM(2)
        for i, kwargs in enumerate((dict(priority=-1), dict(prompt_token_ids=[1] * 7),
                                   dict(sampling_params=None), dict(session_id="test"),
                                   dict(lora_request=object()), dict(cache_salt="private"),
                                   dict(resumable=True), dict(trace_headers={"a": "x"}),
                                   dict(sampling_params=NS(n=1, temperature=.7)))):
            self.assertEqual(await engine.send(request(i, **kwargs)), i)
        await engine.send(request("child"), parent=object())
        engine.engine_core = object()
        await engine.send(request("other"))
        self.assertEqual(engine.sent, list(range(9)) + ["child", "other"])
        self.assertFalse(hasattr(engine, "_weave_admission"))

    async def test_short_peers_cannot_overtake_a_partial_group(self):
        engine = FakeLLM(3)
        await self.submit(engine, request("long"), request("short", prompt_token_ids=[4]),
                          request("short2", prompt_token_ids=[5]))
        self.assertEqual(engine.sent, ["long", "short", "short2"])

    async def test_short_peer_cannot_overtake_an_already_flushed_full_group(self):
        engine = FakeLLM(2)
        await self.submit(engine, request("first"), request("second"),
                          request("short", prompt_token_ids=[1]))
        self.assertEqual(engine.sent, ["first", "second", "short"])

    async def test_cancelled_bypass_does_not_block_other_waiters(self):
        engine = FakeLLM(2)
        first = asyncio.create_task(engine.send(request("long")))
        drop = asyncio.create_task(engine.send(request("drop", prompt_token_ids=[4])))
        last = asyncio.create_task(engine.send(request("short", prompt_token_ids=[5])))
        asyncio.get_running_loop().call_soon(drop.cancel)
        with self.assertRaises(asyncio.CancelledError):
            await drop
        await asyncio.wait_for(asyncio.gather(first, last), 1)
        self.assertEqual(engine.sent, ["long", "short"])
        self.assertEqual(engine._weave_admission.waking, 0)
        self.assertFalse(engine.aborts)

    async def test_install_is_idempotent(self):
        hook = FakeLLM._add_request
        burst.install(FakeLLM)
        self.assertIs(FakeLLM._add_request, hook)


if __name__ == "__main__":
    unittest.main()
