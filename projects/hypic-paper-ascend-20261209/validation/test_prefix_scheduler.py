"""CPU tests for the v0.30 scheduling seam. No vLLM or accelerator required."""

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch


SOURCE = (Path(__file__).resolve().parents[1]
          / "monkeypatch/hypic-prefix/hypic_prefix/scheduler.py")
SPEC = importlib.util.spec_from_file_location("prefix_scheduler_test_target", SOURCE)
target = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(target)

N = 16384
IDS = list(range(2 * N))
SHA = hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in IDS[:N])).hexdigest()


def request(name, **overrides):
    row = NS(
        request_id=name, status="waiting", prompt_token_ids=IDS.copy(),
        num_tokens=2 * N, num_prompt_tokens=2 * N, num_preemptions=0,
        num_computed_tokens=0, num_output_placeholders=0,
        spec_token_ids=[], mm_features=[], lora_request=None,
        prompt_embeds=None, prompt_is_token_ids=None, pooling_params=None,
        sampling_params=NS(prompt_logprobs=None), cache_salt=None,
        skip_reading_prefix_cache=False, kv_transfer_params=None,
        num_stale_output_tokens=0, num_in_flight_tokens=0, ec_transfer_params=None,
        resumable=False, session_id=None, abort_immediately=False, prefill_stats=Mock(),
    )
    vars(row).update(overrides)
    return row


def prompt(name, tokens, **overrides):
    return request(name, prompt_token_ids=tokens, num_tokens=len(tokens),
                   num_prompt_tokens=len(tokens), **overrides)


def digest(tokens):
    return hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in tokens)).hexdigest()


class Queue(list):
    def peek_request(self):
        return self[0]


class Native:
    """Model the budget, page reservation, then post-schedule position advance."""

    def __init__(self):
        self.parallel_config = NS(
            tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=1,
        )
        self.scheduler_config = NS(
            enable_chunked_prefill=True, async_scheduling=True, long_prefill_token_threshold=0,
            max_num_batched_tokens=30000,
        )
        self.cache_config = NS(enable_prefix_caching=False, mamba_cache_mode="none")
        self.kv_cache_manager = NS(enable_caching=False)
        self.vllm_config = NS(speculative_config=None)
        self.num_spec_tokens = self.num_lookahead_tokens = 0
        self.dcp_world_size = self.pcp_world_size = 1
        self.connector = self.ec_connector = None
        self.use_v2_model_runner = self.is_encoder_decoder = False
        self.waiting, self.skipped_waiting = Queue(), Queue()
        self.running, self.requests = [], {}
        self.current_step, self.budget = 0, 30000
        self.max_num_scheduled_tokens = self.budget
        self.allocate = Mock(return_value=True)

    def _select_waiting_queue_for_scheduling(self):
        return self.skipped_waiting or self.waiting

    def _reserve_prefill_lookahead(self, req, start, n):
        return n

    def schedule(self, throttle_prefills=False):
        self.current_step += 1
        budget = self.budget
        rows, counts = [], {}

        def reserve(req):
            start = req.num_computed_tokens
            cap = self.scheduler_config.long_prefill_token_threshold or budget
            n = min(req.num_tokens - start, budget, cap)
            n = self._reserve_prefill_lookahead(req, start, n)
            if not n or not self.allocate(req.request_id, start, n):
                return 0
            counts[req.request_id] = n
            return n

        for req in self.running:
            if budget:
                budget -= reserve(req)
        while budget and not throttle_prefills and (self.waiting or self.skipped_waiting):
            queue = self._select_waiting_queue_for_scheduling()
            req = queue.peek_request()
            n = reserve(req)
            if not n:
                break
            budget -= n
            start = req.num_computed_tokens
            if req.status == "waiting":
                rows.append(NS(req_id=req.request_id, num_computed_tokens=start,
                               block_ids=(range((start + n + 127) // 128), [1])))
            queue.pop(0)
            self.running.append(req)
            self.requests[req.request_id] = req
            req.status = "running"
        for rid, n in counts.items():
            self.requests[rid].num_computed_tokens += n
        return NS(scheduled_new_reqs=rows, num_scheduled_tokens=counts)


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)

        class Scheduler(Native):
            pass

        modules = {
            "vllm.v1.core.sched.scheduler": NS(Scheduler=Scheduler),
            "vllm.v1.request": NS(RequestStatus=NS(WAITING="waiting")),
        }
        env = patch.dict(os.environ, X_PREFIX_DIR=str(self.path), HYPIC_TRACE="1")
        env.start()
        self.addCleanup(env.stop)
        with patch.dict(sys.modules, modules):
            target.install()
            installed = Scheduler.schedule
            target.install()
            self.assertIs(Scheduler.schedule, installed)
        self.s = Scheduler()

    def test_aligned_never_inserts_an_artificial_boundary(self):
        with patch.dict(os.environ,HYPIC_NATIVE_BOUNDARIES="1"):
            self.s.max_num_scheduled_tokens=self.s.scheduler_config.max_num_batched_tokens=40960
            self.s.budget=40960
            self.assertEqual(self.admit(request("unsplit")).num_scheduled_tokens["unsplit"],2*N)
            self.native("unsplit")
            self.s.scheduler_config.long_prefill_token_threshold=8193
            self.assertEqual(self.admit(request("odd")).num_scheduled_tokens["odd"],8193)
            self.native("odd")

    def test_aligned_real_chunk_then_reuse(self):
        with patch.dict(os.environ,HYPIC_NATIVE_BOUNDARIES="1"):
            self.s.scheduler_config.long_prefill_token_threshold=N
            self.ready()
            r=request("hot")
            self.assertEqual(self.admit(r).num_scheduled_tokens["hot"],N)
            self.assertEqual(self.item("hot")["mode"],"hot")
            self.s.scheduler_config.long_prefill_token_threshold=N//2
            q=request("new-depth")
            self.assertEqual(self.admit(q).num_scheduled_tokens["new-depth"],N//2)
            self.assertEqual(self.item("new-depth")["mode"],"cold")

    def test_aligned_defers_a_fragmented_suffix(self):
        with patch.dict(os.environ,HYPIC_NATIVE_BOUNDARIES="1"):
            self.s.scheduler_config.long_prefill_token_threshold=N
            self.ready()
            self.s.budget=8190
            hot=request("retry")
            self.assertFalse(self.admit(hot).num_scheduled_tokens)
            self.assertEqual(hot.num_computed_tokens,0)
            self.native("retry")
            self.s.budget=N
            self.assertEqual(self.s.schedule().num_scheduled_tokens["retry"],N)
            self.assertEqual(self.item("retry")["mode"],"hot")

    def test_fragmented_queue_eventually_advances_natively(self):
        with patch.dict(os.environ,HYPIC_NATIVE_BOUNDARIES="1"):
            self.s.scheduler_config.long_prefill_token_threshold=N
            self.ready()
            self.s.budget=N-1
            r=request("retry")
            short=prompt("later",IDS[:300])
            self.assertFalse(self.admit(r,short).num_scheduled_tokens)
            self.assertFalse(self.s.schedule().num_scheduled_tokens)
            self.assertEqual(self.s.schedule().num_scheduled_tokens,{"retry":N-1})
            self.native("retry")
            self.s.running.clear()
            self.assertEqual(self.s.schedule().num_scheduled_tokens,{"later":300})
            self.assertFalse(self.s._hypic_prefix_session.fragments)

    def test_short_suffix_cannot_prove_native_prefix_width(self):
        with patch.dict(os.environ,HYPIC_NATIVE_BOUNDARIES="1"):
            self.s.scheduler_config.long_prefill_token_threshold=N
            self.ready()
            self.s.budget=N//2
            r=prompt("short-tail",IDS[:N+640])
            output=self.admit(r)
            self.assertEqual(output.num_scheduled_tokens,{"short-tail":N//2})
            self.assertEqual(output.scheduled_new_reqs[0].num_computed_tokens,0)
            self.native("short-tail")

    def test_change_after_reserve_cannot_be_a_hot_hit(self):
        with patch.dict(os.environ,HYPIC_NATIVE_BOUNDARIES="1"):
            self.s.scheduler_config.long_prefill_token_threshold=N
            self.ready()
            self.s.waiting.append(request("shrink"))
            def altered(sched,**kwargs):
                out=Native.schedule(sched,**kwargs)
                out.num_scheduled_tokens["shrink"]-=1
                return out
            with self.assertRaisesRegex(RuntimeError,"admission width"):
                target._schedule(self.s,altered,self.s._hypic_prefix_session,"waiting",False)
            self.native("shrink")

    def test_fixed_native_cap_is_opt_in(self):
        self.s.scheduler_config.enable_chunked_prefill=False
        self.s.scheduler_config.long_prefill_token_threshold=N
        with patch.dict(os.environ,HYPIC_NATIVE_BOUNDARIES="0"):
            self.assertFalse(target._supported(self.s))
        with patch.dict(os.environ,HYPIC_NATIVE_BOUNDARIES="1"):
            self.assertTrue(target._supported(self.s))
            self.ready()
            self.assertEqual(self.admit(request("hot-fixed")).num_scheduled_tokens["hot-fixed"],N)
            self.assertEqual(self.item("hot-fixed")["mode"],"hot")
            for width in (0,128,1025,16385,None):
                self.assertFalse(target.fixed_boundary(width))
            self.s.max_num_scheduled_tokens=N-1
            self.assertFalse(target._supported(self.s))

    def ready(self):
        self.admit(request("seed"))
        self.acknowledge("seed")
        self.s.running.clear()

    def admit(self, *requests):
        self.s.running.clear()
        self.s.waiting.extend(requests)
        return self.s.schedule()

    def ticket(self, rid, rank=0):
        return self.path / "tickets" / str(rank) / hashlib.sha256(rid.encode()).hexdigest()

    def item(self, rid):
        rows = [json.loads(self.ticket(rid, rank).read_bytes()) for rank in range(4)]
        self.assertTrue(all(row == rows[0] for row in rows))
        self.assertEqual(set(rows[0]), {"mode", "tokens", "prefix", "slot", "epoch"})
        return rows[0]

    def native(self, rid):
        self.assertFalse(any(self.ticket(rid, rank).exists() for rank in range(4)))

    def acknowledge(self, rid, ranks=range(4)):
        row = self.item(rid)
        self.assertEqual(row["mode"], "cold")
        for rank in ranks:
            (self.path/f"slot-{row['slot']}-rank-{rank}.ready").write_text(str(row["epoch"]))
        return row

    def receipts(self):
        return [json.loads(line) for line in (self.path / "scheduler.jsonl").read_text().splitlines()]

    def test_cold_warmups_and_hot_queries_share_native_budget(self):
        self.s.waiting.extend([request("a"), request("b")])
        first = self.s.schedule()
        self.assertEqual(first.num_scheduled_tokens, {"a": N, "b": 30000 - N})
        self.assertEqual(self.s.scheduler_config.long_prefill_token_threshold, 0)
        self.assertEqual([x["mode"] for x in self.receipts()], ["cold", "native"])
        self.assertEqual(self.acknowledge("a"),
                         dict(mode="cold", slot=0, epoch=1, prefix=SHA, tokens=N))
        self.native("b")
        self.s.running.clear()
        hot = request("hot/1")
        hot.prompt_token_ids[N] += 100
        self.s.waiting.extend([hot, request("hot2"), request("deferred")])
        step = self.s.schedule()
        self.assertEqual(step.num_scheduled_tokens, {"hot/1": N, "hot2": 30000 - N})
        self.assertEqual([r.num_computed_tokens for r in step.scheduled_new_reqs], [N, N])
        self.assertEqual(self.receipts()[-1]["block_counts"], [235, 1])
        self.assertEqual(hot.num_computed_tokens, 2 * N)
        self.assertEqual(self.s.waiting[0].num_computed_tokens, 0)
        for rid in ("hot/1", "hot2"):
            self.assertEqual(self.item(rid), dict(mode="hot", slot=0, epoch=1, prefix=SHA, tokens=N))
        self.assertFalse(self.ticket("deferred").exists())
        hot.prefill_stats.set.assert_called_once_with(
            num_prompt_tokens=2 * N, num_local_cached_tokens=0, num_external_cached_tokens=N,
        )
        self.assertFalse(self.s.cache_config.enable_prefix_caching)
        self.assertFalse(self.s.kv_cache_manager.enable_caching)

    def test_cold_boundary_under_smaller_nondividing_budget(self):
        self.s.budget = self.s.max_num_scheduled_tokens = 6000
        step = self.admit(request("a"), request("b"))
        self.assertEqual(step.num_scheduled_tokens, {"a": 5888, "b": 112})
        self.assertEqual(self.s.scheduler_config.long_prefill_token_threshold, 0)
        self.assertEqual(self.acknowledge("a")["tokens"], 5888)
        self.native("b")
        step = self.admit(request("hit"))
        self.assertEqual(step.scheduled_new_reqs[0].num_computed_tokens, 5888)
        self.assertEqual(self.item("hit")["mode"], "hot")

    def test_wrong_or_missing_rank_never_issues_ticket(self):
        self.ready()
        file = self.path / "slot-0-rank-2.ready"
        for index, value in enumerate((b"f" * 64, SHA.encode()[:57], None)):
            if value is None:
                file.unlink()
            else:
                file.write_bytes(value)
            self.s.waiting.append(request(str(index)))
            row = self.s.schedule().scheduled_new_reqs[0]
            self.assertEqual(row.num_computed_tokens, 0)
            self.assertFalse(self.ticket(row.req_id).exists())
            self.s.running.clear()

    def test_ineligible_and_recomputed_inputs_are_native(self):
        self.ready()
        for changes in (
            dict(prompt_token_ids=None), dict(prompt_token_ids=IDS[:-1]),
            dict(num_tokens=2 * N + 1), dict(lora_request=object()),
            dict(mm_features=[1]), dict(spec_token_ids=[1]), dict(cache_salt="private"),
            dict(skip_reading_prefix_cache=True), dict(sampling_params=NS(prompt_logprobs=1)),
            dict(prompt_embeds=object()), dict(num_preemptions=1), dict(status="preempted"),
            dict(num_in_flight_tokens=1), dict(num_stale_output_tokens=1),
            dict(ec_transfer_params={}), dict(session_id="previous"), dict(resumable=True),
            dict(sampling_params=None), dict(pooling_params=object()), dict(abort_immediately=True),
            dict(kv_transfer_params={}), dict(num_output_placeholders=1), dict(prompt_is_token_ids=[]),
        ):
            with self.subTest(changes=list(changes)):
                self.s.waiting.append(request("skip", **changes))
                step = self.s.schedule()
                self.assertEqual(step.num_scheduled_tokens, {"skip": 30000})
                self.assertFalse(self.ticket("skip").exists())
                self.s.running.clear()

    def test_failed_allocation_rolls_back_and_rechecks_quorum(self):
        self.ready()
        req = request("retry")
        self.s.skipped_waiting.append(req)
        self.s.allocate.return_value = False
        self.s.schedule()
        self.s.allocate.assert_called_with("retry", N, N)
        self.assertEqual(req.num_computed_tokens, 0)
        self.assertFalse(self.ticket("retry").exists())
        self.assertEqual(len(self.receipts()), 1)
        (self.path / "slot-0-rank-1.ready").unlink()
        self.s.allocate.return_value = True
        self.s.schedule()
        self.s.allocate.assert_called_with("retry", 0, 30000)
        self.native("retry")

    def test_hook_and_position_restore_on_exception(self):
        self.ready()
        req = request("fail")
        self.s.waiting.append(req)
        self.s.allocate.side_effect = RuntimeError("allocation")
        with self.assertRaisesRegex(RuntimeError, "allocation"):
            self.s.schedule()
        self.assertEqual(req.num_computed_tokens, 0)
        self.assertNotIn("_select_waiting_queue_for_scheduling", vars(self.s))
        self.assertNotIn("_reserve_prefill_lookahead", vars(self.s))
        self.assertFalse(self.ticket("fail").exists())

    def test_decode_without_waiters_does_no_prefix_io(self):
        self.ready()
        self.s.waiting.append(request("decode"))
        self.s.schedule()
        self.s.running[0].num_tokens += 1
        with patch.object(Path, "open", side_effect=AssertionError):
            self.assertEqual(self.s.schedule().num_scheduled_tokens, {"decode": 1})

    def test_native_prefill_throttle_is_forwarded(self):
        self.ready()
        self.s.waiting.append(request("deferred"))
        self.assertEqual(self.s.schedule(True).num_scheduled_tokens, {})
        self.assertEqual(self.s.schedule(throttle_prefills=True).num_scheduled_tokens, {})
        self.assertEqual(self.s.waiting[0].num_computed_tokens, 0)
        self.assertFalse(self.ticket("deferred").exists())

    def test_self_discovery_uses_the_longest_observed_aligned_prefix(self):
        self.ready()
        shared = IDS[:4150]
        ids = shared + [7001]*4080
        self.admit(prompt("learn", ids))
        self.assertEqual(self.acknowledge("learn"),
                         dict(mode="cold", slot=1, epoch=2, tokens=4096, prefix=digest(IDS[:4096])))
        # Both entries match. The longer published boundary wins.
        self.admit(prompt("long", IDS+[2099]*17))
        self.assertEqual(self.item("long")["tokens"], N)
        short = prompt("short", shared+[1901]*2)
        step = self.admit(short)
        self.assertEqual(step.num_scheduled_tokens["short"], len(shared)+2-4096)
        self.assertEqual(self.item("short")["mode"], "hot")
        self.assertEqual(self.item("short")["tokens"], 4096)
        short.prefill_stats.set.assert_called_once_with(
            num_prompt_tokens=len(short.prompt_token_ids), num_local_cached_tokens=0,
            num_external_cached_tokens=4096)
        # One token inside that boundary changed. The new row cannot reuse it.
        changed = list(short.prompt_token_ids)
        changed[4095] += 1
        self.admit(prompt("changed", changed))
        self.assertEqual(self.item("changed")["mode"], "cold")
        self.assertEqual(self.item("changed")["tokens"], 3968)

    def test_length_and_threshold_edges(self):
        for n in (1, 256, 1024, 1025):
            step = self.admit(prompt("tiny", IDS[:n]))
            self.assertEqual(step.num_scheduled_tokens, {"tiny": n})
            self.native("tiny")
        self.admit(prompt("small", IDS[:1026]))
        self.assertEqual(self.acknowledge("small")["tokens"], 1024)
        self.admit(prompt("tiny-hit", IDS[:1026]))
        self.assertEqual(self.item("tiny-hit")["mode"], "hot")
        self.s.scheduler_config.long_prefill_token_threshold = 900
        self.assertEqual(self.admit(request("limited")).num_scheduled_tokens["limited"], 900)
        self.native("limited")
        self.s.scheduler_config.long_prefill_token_threshold = 2100
        self.admit(prompt("aligned", [22]*3001))
        self.assertEqual(self.acknowledge("aligned")["tokens"], 2048)

    def test_partial_cold_never_publishes_or_learns(self):
        self.s.budget = 8000  # smaller than declared capacity due to pending work
        step = self.admit(request("partial"))
        self.assertEqual(step.num_scheduled_tokens["partial"], 8000)
        self.native("partial")
        session = self.s._hypic_prefix_session
        self.assertFalse(session.entries)
        self.assertFalse(session.history)
        self.assertEqual(self.receipts()[-1]["mode"], "native")
        self.s.budget = 30000
        self.admit(request("complete"))
        self.assertEqual(self.item("complete")["mode"], "cold")

    def test_lru_eviction_must_wait_for_all_ranks_of_new_generation(self):
        a,b,c = ([i]*2300 for i in (12,13,14))
        self.admit(prompt("a", a), prompt("b", b))
        first = self.acknowledge("a")
        second = self.acknowledge("b")
        self.assertNotEqual(first["slot"], second["slot"])
        self.admit(prompt("touch", a))
        self.assertEqual(self.item("touch"), dict(first, mode="hot"))
        self.admit(prompt("replace", c))
        new = self.acknowledge("replace", range(3))
        self.assertEqual(new["slot"], second["slot"])
        self.assertGreater(new["epoch"], second["epoch"])
        # The fourth file still refers to b. Even a matching c input is not ready.
        self.admit(prompt("pending", c), prompt("survivor", a))
        self.native("pending")
        self.assertEqual(self.item("survivor"), dict(first, mode="hot"))
        self.acknowledge("replace", [3])
        self.admit(prompt("new-hit", c), prompt("other-hit", a))
        self.assertEqual(self.item("new-hit"), dict(new, mode="hot"))
        self.assertEqual(self.item("other-hit"), dict(first, mode="hot"))

    def test_concurrent_reservations_cannot_overwrite_a_hit(self):
        a,b,c,d = ([i]*3200 for i in (40,41,42,43))
        self.admit(prompt("a", a), prompt("b", b), prompt("c-not-ready", c))
        self.native("c-not-ready")
        self.admit(prompt("no-slot", d), prompt("unready", a))
        self.native("no-slot")
        self.native("unready")
        first = self.acknowledge("a")
        second = self.acknowledge("b")
        self.admit(prompt("hit-first", a), prompt("replace-second", c), prompt("evicted", b),
                   prompt("dup", c), prompt("again", a), prompt("both-busy", d))
        self.assertEqual(self.item("hit-first"), dict(first, mode="hot"))
        self.assertEqual(self.item("again"), dict(first, mode="hot"))
        self.assertEqual(self.item("replace-second")["slot"], second["slot"])
        self.assertEqual(self.item("replace-second")["mode"], "cold")
        for rid in ("evicted","dup","both-busy"):
            self.native(rid)

    def test_disabled_trace_still_delivers_worker_tickets(self):
        with patch.dict(os.environ, HYPIC_TRACE="0"):
            self.ready()
            self.admit(request("hit"))
        self.assertFalse((self.path/"scheduler.jsonl").exists())
        self.assertEqual(self.item("hit")["mode"], "hot")

    def test_history_only_keeps_bounded_digests(self):
        for i in range(36):
            rid = f"doc-{i}"
            self.admit(prompt(rid,[i]*(N+2)))
            self.acknowledge(rid)
        state = self.s._hypic_prefix_session
        self.assertEqual(len(state.entries), 2)
        self.assertEqual(len(state.history), 4096)
        self.assertTrue(all(isinstance(k, str) and len(k)==64 and v is None
                            for k,v in state.history.items()))
        self.assertNotIn(digest([0]*N), state.history)
        self.assertIn(digest([35]*N), state.history)

    def test_invalid_token_encoding_defers_to_native_input_handling(self):
        for token in (-1, 2**32, 0.1, "x", None):
            with self.subTest(token=token):
                step = self.admit(prompt("invalid", [token]+IDS[1:]))
                self.assertEqual(step.num_scheduled_tokens["invalid"], 30000)
                self.native("invalid")
        self.assertFalse(self.s._hypic_prefix_session.entries)

    def test_hot_single_token_is_deferred_to_avoid_decode_routing(self):
        self.ready()
        self.s.budget = N + 1
        self.s.waiting.extend([request("first"), request("last")])
        self.assertEqual(self.s.schedule().num_scheduled_tokens, {"first": N})
        self.assertEqual(self.s.waiting[0].num_computed_tokens, 0)
        self.assertFalse(self.ticket("last").exists())
        self.s.running.clear()
        self.assertEqual(self.s.schedule().num_scheduled_tokens, {"last": N})
        self.assertEqual(self.item("last")["prefix"], SHA)

    def test_native_apc_and_mtp_untouched(self):
        self.s.cache_config.enable_prefix_caching = True
        self.s.waiting.append(request("native"))
        self.assertEqual(self.s.schedule().num_scheduled_tokens, {"native": 30000})
        self.assertTrue(self.s.cache_config.enable_prefix_caching)
        self.s.running.clear()
        self.s.cache_config.enable_prefix_caching = False
        self.s.vllm_config.speculative_config = object()
        self.s.waiting.append(request("mtp"))
        self.assertEqual(self.s.schedule().num_scheduled_tokens, {"mtp": 30000})
        self.assertFalse(any(self.path.iterdir()))

    def test_stale_service_is_rejected(self):
        (self.path / "rank-1.ready").write_bytes(SHA.encode())
        self.s.waiting.append(request("stale"))
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.s.schedule()


if __name__ == "__main__":
    unittest.main()
