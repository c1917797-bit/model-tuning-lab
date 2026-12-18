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
        with patch.dict(sys.modules, modules), patch.dict(
            os.environ, X_PREFIX_DIR=str(self.path), X_PREFIX_SHA=SHA,
        ):
            target.install()
            installed = Scheduler.schedule
            target.install()
            self.assertIs(Scheduler.schedule, installed)
        self.s = Scheduler()

    def ready(self):
        self.s.waiting.append(request("seed"))
        self.s.schedule()
        self.s.running.clear()
        for rank in range(4):
            (self.path / f"rank-{rank}.ready").write_bytes(SHA.encode() + b"\n")

    def ticket(self, rid):
        return self.path / "tickets" / hashlib.sha256(rid.encode()).hexdigest()

    def receipts(self):
        return [json.loads(line) for line in (self.path / "scheduler.jsonl").read_text().splitlines()]

    def test_cold_warmups_and_hot_queries_share_native_budget(self):
        self.s.waiting.extend([request("a"), request("b")])
        first = self.s.schedule()
        self.assertEqual(first.num_scheduled_tokens, {"a": N, "b": 30000 - N})
        self.assertEqual(self.s.scheduler_config.long_prefill_token_threshold, 0)
        self.assertFalse(any((self.path / "tickets").iterdir()))
        self.assertEqual([x["mode"] for x in self.receipts()], ["cold", "cold"])

        self.s.running.clear()
        for rank in range(4):
            (self.path / f"rank-{rank}.ready").write_bytes(SHA.encode())
        hot = request("hot/1")
        hot.prompt_token_ids[N] += 100
        self.s.waiting.extend([hot, request("hot2"), request("deferred")])
        step = self.s.schedule()
        self.assertEqual(step.num_scheduled_tokens, {"hot/1": N, "hot2": 30000 - N})
        self.assertEqual([r.num_computed_tokens for r in step.scheduled_new_reqs], [N, N])
        self.assertEqual(self.receipts()[-1]["block_counts"], [235, 1])
        self.assertEqual(hot.num_computed_tokens, 2 * N)
        self.assertEqual(self.s.waiting[0].num_computed_tokens, 0)
        self.assertEqual(self.ticket("hot/1").read_text(), SHA)
        self.assertFalse(self.ticket("deferred").exists())
        hot.prefill_stats.set.assert_called_once_with(
            num_prompt_tokens=2 * N, num_local_cached_tokens=0, num_external_cached_tokens=N,
        )
        self.assertFalse(self.s.cache_config.enable_prefix_caching)
        self.assertFalse(self.s.kv_cache_manager.enable_caching)

    def test_cold_boundary_under_smaller_nondividing_budget(self):
        self.s.budget = 6000
        self.s.waiting.extend([request("a"), request("b")])
        chunks = [self.s.schedule().num_scheduled_tokens["a"] for _ in range(3)]
        self.assertEqual(chunks, [6000, 6000, 4384])
        self.assertEqual(self.s.scheduler_config.long_prefill_token_threshold, 0)
        self.assertIsNone(self.s._hypic_prefix_session.warmup)

    def test_wrong_or_missing_rank_never_issues_ticket(self):
        self.ready()
        file = self.path / "rank-2.ready"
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

    def test_unrelated_and_recomputed_inputs_are_native(self):
        self.ready()
        wrong = IDS.copy()
        wrong[N - 1] += 1
        for changes in (
            dict(prompt_token_ids=wrong), dict(prompt_token_ids=IDS[:-1]),
            dict(num_tokens=2 * N + 1), dict(lora_request=object()),
            dict(mm_features=[1]), dict(spec_token_ids=[1]), dict(cache_salt="private"),
            dict(skip_reading_prefix_cache=True), dict(sampling_params=NS(prompt_logprobs=1)),
            dict(prompt_embeds=object()), dict(num_preemptions=1), dict(status="preempted"),
            dict(num_in_flight_tokens=1), dict(num_stale_output_tokens=1),
            dict(ec_transfer_params={}), dict(session_id="previous"),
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
        (self.path / "rank-1.ready").unlink()
        self.s.allocate.return_value = True
        self.s.schedule()
        self.s.allocate.assert_called_with("retry", 0, N)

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

    def test_hot_single_token_is_deferred_to_avoid_decode_routing(self):
        self.ready()
        self.s.budget = N + 1
        self.s.waiting.extend([request("first"), request("last")])
        self.assertEqual(self.s.schedule().num_scheduled_tokens, {"first": N})
        self.assertEqual(self.s.waiting[0].num_computed_tokens, 0)
        self.assertFalse(self.ticket("last").exists())
        self.s.running.clear()
        self.assertEqual(self.s.schedule().num_scheduled_tokens, {"last": N})
        self.assertEqual(self.ticket("last").read_text(), SHA)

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
