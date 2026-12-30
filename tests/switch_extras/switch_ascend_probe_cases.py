"""Real process/clock and patch lifecycle checks. Synthetic schedules, no accelerator imports."""

from copy import deepcopy
from hashlib import sha256
import multiprocessing
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_probe as probe
    import switch_ascend_probe_worker as rank
    import switch_rank_runtime as runtime
    import switch_rewrite_capture as capture
    import switch_rewrite_execution as execution
    from switch_trial import digest

CFG = dict(
    graph=0,
    kv_cache_gib=1,
    tp=2,
    pp=1,
    dp=1,
    batch=2,
    max_num_seqs=2,
    max_num_batched_tokens=128,
    max_model_len=256,
    prefill_chunk=64,
    prefix_cache=0,
    mtp=1,
)
ARM = dict(devices=2, fixture=True)
SID = digest("local fixture")
CLOCK = digest("local clock")


_original_counter = time.perf_counter_ns


def _process_clock():
    # CPython < 3.10 on Windows subtracts a different startup value in
    # each process. Use the actual host QPC ticks for this transport test.
    if sys.platform != "win32" or sys.version_info >= (3, 10):
        return _original_counter()
    import ctypes

    q, f = ctypes.c_longlong(), ctypes.c_longlong()
    if not (
        ctypes.windll.kernel32.QueryPerformanceFrequency(ctypes.byref(f))
        and ctypes.windll.kernel32.QueryPerformanceCounter(ctypes.byref(q))
    ):
        raise OSError("no common CPU clock")
    return q.value * 10**9 // f.value


class Runner:
    pass


class Worker:
    def __init__(self, index, barrier=None):
        self.rank = index
        self.model_runner = Runner()
        self.barrier = barrier
        self.vllm_config = NS(
            parallel_config=NS(
                tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1
            ),
            scheduler_config=NS(
                max_num_scheduled_tokens=None,
                max_num_seqs=2,
                max_num_batched_tokens=128,
                enable_chunked_prefill=True,
                long_prefill_token_threshold=CFG["prefill_chunk"],
                async_scheduling=False,
            ),
            model_config=NS(max_model_len=256, enforce_eager=True),
            compilation_config=NS(cudagraph_mode=NS(name="NONE")),
            speculative_config=NS(num_speculative_tokens=1),
            cache_config=NS(
                enable_prefix_caching=False, kv_cache_memory_bytes=1 << 30, mamba_cache_mode="none"
            ),
        )

    def execute_model(self, scheduler_output):
        self.inputs = scheduler_output
        if self.barrier is not None:
            self.barrier.wait(timeout=8)

    def sample_tokens(self):
        count = 1 if self.inputs.scheduled_new_reqs else 2
        keys = list(self.inputs.num_scheduled_tokens)
        return NS(req_ids=keys, sampled_token_ids=[[1] * count for _ in keys])


def where(worker):
    return dict(rank=worker.rank, replica=0, stage=0, lane=worker.rank, device=worker.rank, world=2)


def _child(pipe, index, barrier):
    obj = Worker(index, barrier)
    with (
        patch.object(time, "perf_counter_ns", _process_clock),
        patch.object(rank, "clock_domain", return_value=CLOCK),
        patch.object(rank, "identity", where),
        patch.object(rank, "_memory", return_value=1024 + index),
    ):
        while True:
            msg = pipe.recv()
            if msg is None:
                pipe.send(
                    not hasattr(obj, rank._ATTR)
                    and "execute_model" not in vars(obj)
                    and "sample_tokens" not in vars(obj)
                )
                return
            fn, args = msg
            try:
                result = fn(obj, *args)
            except Exception as exc:
                result = exc
            pipe.send(result)


def _run(obj, scheduled):
    obj.execute_model(scheduler_output=scheduled)
    return obj.sample_tokens().sampled_token_ids


def schedule(rows, first):
    ids = [k + "-1234ad29" for k in rows]
    new = (
        [
            NS(req_id=k, prompt_token_ids=v, num_computed_tokens=0)
            for k, v in zip(ids, rows.values())
        ]
        if first
        else []
    )
    counts = {k: len(v) if first else 2 for k, v in zip(ids, rows.values())}
    return NS(
        scheduled_new_reqs=new,
        num_scheduled_tokens=counts,
        total_num_scheduled_tokens=sum(counts.values()),
        scheduled_spec_decode_tokens={} if first else {k: [1] for k in ids},
    )


class Engine:
    """A small RPC transport using two independent spawned Python processes."""

    def __init__(self):
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(2)
        self.members = []
        self.pending = {}
        self.first = True
        for i in range(2):
            parent, child = context.Pipe()
            p = context.Process(target=_child, args=(child, i, barrier))
            p.start()
            child.close()
            self.members.append((p, parent))

    def collective_rpc(self, method, *, args, timeout):
        for _, pipe in self.members:
            pipe.send((method, args))
        deadline = time.monotonic() + timeout
        replies = []
        for _, pipe in self.members:
            if not pipe.poll(max(0, deadline - time.monotonic())):
                raise TimeoutError("test RPC")
            replies.append(pipe.recv())
        for reply in replies:
            if isinstance(reply, Exception):
                raise reply
        return replies

    def shutdown(self):
        clean = []
        for proc, pipe in self.members:
            try:
                pipe.send(None)
                clean.append(pipe.poll(5) and pipe.recv())
                proc.join(5)
            finally:
                pipe.close()
                if proc.is_alive():
                    proc.terminate()
                    proc.join(5)
            clean.append(proc.exitcode == 0)
        return all(clean)

    def add_request(self, rid, prompt, params):
        self.pending[rid] = prompt["prompt_token_ids"]
        return rid + "-1234ad29"

    def abort_request(self, ids):
        for rid in ids:
            self.pending.pop(rid, None)

    def has_unfinished_requests(self):
        return bool(self.pending)

    def step(self):
        done = not self.first
        self.collective_rpc(_run, args=(schedule(self.pending, self.first),), timeout=10)
        reply = []
        for rid, ids in self.pending.items():
            output = NS(
                index=0,
                text="ok",
                token_ids=[7, 8, 2] if done else [7],
                finish_reason="stop" if done else None,
            )
            reply.append(
                NS(
                    request_id=rid,
                    prompt_token_ids=ids,
                    num_cached_tokens=0,
                    finished=done,
                    outputs=[output],
                )
            )
        if done:
            self.pending.clear()
        self.first = done
        return reply


class Plugin:
    def __init__(self, owner):
        self.owner = owner

    def enable(self, pin):
        self.owner.test_patch = pin

    def disable(self):
        del self.owner.test_patch

    def active_sha256(self):
        return getattr(self.owner, "test_patch", None)


def pins():
    return dict(worker=rank._file(Worker), runner=rank._file(Runner))


def contract(settings):
    return dict(
        session="fixture",
        probe_sha256=rank.code_pin(),
        sample_sha256=SID,
        clock_sha256=CLOCK,
        worker_pins=pins(),
        devices=2,
        arm_sha256=digest(ARM),
        settings_sha256=digest(settings),
        settings=settings,
    )


class Session:
    stop_ids = [2]

    def __init__(self, engine):
        self.base = engine

    def launch(self):
        self.owner = probe.attach(
            self.base,
            sample_sha256=SID,
            arm=ARM,
            config=CFG,
            chunked_prefill=True,
            worker_pins=pins(),
            patch=Plugin,
        )
        self.engine = self.owner.engine

    def sampling_factory(self, **kwargs):
        return NS(**kwargs, output_kind="CUMULATIVE", stop=None)

    def encode(self, text, **kwargs):
        return list(text.encode())

    def workers(self):
        return self.owner.workers()

    def state(self):
        return dict(
            arm=ARM,
            config=CFG,
            chunked_prefill=True,
            sample_sha256=SID,
            measurement_purpose="benchmark",
            quiescent=not self.base.pending,
            released=False,
            prefix_cache=False,
            profiling=False,
            apply_chat_template=False,
            add_special_tokens=False,
        )

    def release(self):
        self.owner.close()
        return dict(sample_sha256=SID, quiescent=not self.base.pending, released=True)


class Probe(unittest.TestCase):
    def setUp(self):
        change = patch.object(sys, "path", [SCRIPTS, *sys.path])
        change.start()
        self.addCleanup(change.stop)
        for obj in (probe, rank):
            clock = patch.object(obj, "clock_domain", return_value=CLOCK)
            clock.start()
            self.addCleanup(clock.stop)

    def test_two_process_launch_actual_rpc_measurement_and_unload(self):
        shared = patch.object(time, "perf_counter_ns", _process_clock)
        shared.start()
        self.addCleanup(shared.stop)
        engine = Engine()
        self.addCleanup(lambda: self.assertTrue(engine.shutdown()))
        session = Session(engine)
        create = runtime.make_factory(lambda n, s: session, patch_sha256=digest("test"))
        h = create("new_optimized", SID)
        live = h.start()
        try:
            pids = {row["base"]["pid"] for row in session.owner.metadata}
            self.assertEqual(len(pids), 2)
            self.assertNotIn(os.getpid(), pids)
            texts = ("abc", "xyzp")
            keys = tuple(map(digest, texts))
            hashes = {k: sha256(s.encode()).hexdigest() for k, s in zip(keys, texts)}
            options = dict(
                request_sha256=keys, max_tokens=5, temperature=0, seed=0, ignore_eos=False
            )
            encoding = dict(
                vocab_size=256,
                requests={
                    k: dict(input_ids_sha256=digest(list(s.encode())), input_tokens=len(s))
                    for k, s in zip(keys, texts)
                },
            )
            for i in range(2):
                with patch.object(session, "state", wraps=session.state) as state:
                    group = capture._group(
                        h.generate, texts, keys, hashes, options, 15 * 10**9, encoding=encoding
                    )
                # Eight events (six tokens and two completions), only two engine steps.
                self.assertEqual(len(session.engine.calls), 2)
                self.assertEqual(state.call_count, 4)  # start, step, step, end
                self.assertIsNone(session.engine._on_step)
                group["execution"] = h.read_execution(i)
                mapping = execution.verify(
                    group,
                    CFG,
                    chunked=True,
                    sample=SID,
                    activation=live["activation_sha256"],
                    index=i,
                )
                self.assertEqual(mapping, ((0, 0, 0), (0, 0, 1)))
                self.assertEqual(
                    group["execution"]["ranks"][0]["steps"][1]["slots"],
                    [[0, 0, 1, 2], [1, 0, 1, 2]],
                )
        finally:
            result = h.release()
        self.assertEqual([x["peak_bytes"] for x in result["ranks"]], [1024, 1025])

    def test_foreign_source_or_clock_rejected_before_patch(self):
        with patch.object(rank, "identity", where):
            obj = Worker(0)
            for change in (dict(clock_sha256="drift"), dict(worker_pins={"worker": "drift"})):
                spec = dict(
                    sample_sha256=SID,
                    clock_sha256=CLOCK,
                    worker_pins=pins(),
                    probe_sha256=rank.code_pin(),
                )
                with self.assertRaises(ValueError):
                    rank.dispatch(obj, "attach", SID, (dict(spec, **change), None))
                self.assertNotIn("execute_model", vars(obj))

    def test_cannot_infer_work_from_downstream_output_or_alias_a_prompt(self):
        rid = SID + ":0123456789abcdef0123456789abcdef:" + digest("request")
        raw = dict(
            rank=0,
            replica=0,
            stage=0,
            lane=0,
            rows=[
                dict(
                    rank._scheduler(schedule({rid: [1, 2]}, True)),
                    start_ns=2,
                    end_ns=5,
                    sampled=None,
                )
            ],
        )
        batch = NS(
            admitted={rid: (0, digest("request"), digest([1, 2]))},
            internal={rid + "-1234ad29": rid},
            calls=[(1, 7, {rid: 1})],
        )
        key = rid + "-1234ad29"
        # A non-sampling PP stage can report None. Empty slots may be padded
        # with zero, but actual samples must have run on this rank in this step.
        for sampled in (None, {key: 1}, {key: 1, "idle": 0}):
            with self.subTest(valid=sampled):
                row = dict(raw["rows"][0], sampled=sampled)
                result = probe._trace(dict(raw, rows=[row]), batch)
                self.assertEqual(result["steps"][0]["slots"], [[0, 2, 0, 1]])
        for mutation in (
            dict(end_ns=9),
            dict(sampled={key: 2}),
            dict(sampled={key: True}),
            dict(sampled={key: 1, "foreign": 1}),
            dict(sampled={key: 1, "idle": False}),
            dict(sampled={key: 1, "idle": -1}),
            dict(sampled={key: 1, "idle": 0.0}),
            dict(new={key: [2, digest([2, 1])]}),
        ):
            other = deepcopy(raw)
            other["rows"][0].update(mutation)
            with self.subTest(invalid=mutation), self.assertRaises(ValueError):
                probe._trace(other, batch)

    def test_late_rank_failure_cannot_leave_a_consumable_partial_batch(self):
        # read() drains every remote recorder. A failed join cannot be retried
        # from a partial local queue or by draining those recorders again.
        for bad in (
            dict(index=1),
            dict(index=False),
            dict(rank=True),
            dict(activation=digest("stale")),
            dict(replica=0),
            dict(rows=[dict(start_ns=6, end_ns=9)]),
        ):
            with self.subTest(bad=bad):
                owner = probe._Owner(NS(has_unfinished_requests=lambda: False), SID, 5, 2)
                owner.engine.calls = [(1, 5, {})]
                coords = [dict(rank=i, replica=i, stage=0, lane=0) for i in range(2)]
                owner.metadata = [
                    dict(where=c, state=dict(activation_sha256=digest(c))) for c in coords
                ]
                replies = [dict(c, index=0, activation=digest(c), rows=[]) for c in coords]
                replies[-1].update(bad)
                with patch.object(owner, "call", return_value=replies) as rpc:
                    for rank_id in (0, 0, 1):
                        with self.assertRaises(ValueError):
                            owner.consume(rank_id, 0)
                    self.assertEqual(owner.queue, {})
                    self.assertEqual(owner.index, 0)
                    rpc.assert_called_once_with("read", 0)
                    owner.close()
                    rpc.assert_called_with("abort", owner.session)

    def test_worker_threshold_must_match_at_attach_and_on_every_snapshot(self):
        obj = Worker(0)
        scheduler = obj.vllm_config.scheduler_config
        spec = contract(dict(CFG, chunked_prefill=True))
        with patch.object(rank, "identity", where):
            scheduler.long_prefill_token_threshold = 32
            with self.assertRaisesRegex(ValueError, "settings drift"):
                rank.dispatch(obj, "attach", SID, (spec, None))
            self.assertNotIn("execute_model", vars(obj))
            scheduler.long_prefill_token_threshold = 64
            attached = rank.dispatch(obj, "attach", SID, (spec, None))
            try:
                self.assertEqual(attached["base"]["settings"]["prefill_chunk"], 64)
                scheduler.long_prefill_token_threshold = 32
                with self.assertRaisesRegex(ValueError, "changed"):
                    rank.dispatch(obj, "state", SID, ())
            finally:
                rank.dispatch(obj, "abort", SID, ("fixture",))
            self.assertNotIn("execute_model", vars(obj))

    def test_inspection_binds_each_rank_threshold_and_rejects_malformed_values(self):
        workers = [Worker(i) for i in range(2)]

        def rpc(method, *, args, timeout):
            return [method(w, *args) for w in workers]

        engine = NS(collective_rpc=rpc, has_unfinished_requests=lambda: False)
        scheduler = workers[1].vllm_config.scheduler_config
        with patch.object(rank, "identity", where):
            rows = probe.inspect_workers(engine, sample_sha256=SID, worker_pins=pins())
            self.assertEqual([r["settings"]["prefill_chunk"] for r in rows], [64, 64])
            scheduler.long_prefill_token_threshold = 32
            with self.assertRaisesRegex(ValueError, "effective settings"):
                probe.inspect_workers(engine, sample_sha256=SID, worker_pins=pins())
            for enabled, values in ((True, (0, True, 64.0, -1, 257)), (False, (False, 0.0, 64))):
                scheduler.enable_chunked_prefill = enabled
                for bad in (*values, None):
                    if bad is None:
                        del scheduler.long_prefill_token_threshold
                    else:
                        scheduler.long_prefill_token_threshold = bad
                    with self.subTest(enabled=enabled, bad=bad), self.assertRaises(ValueError):
                        rank.inspect_rank(workers[1], SID, None, "inspect")

    def test_reviewed_threshold_defaults_and_disabled_chunking(self):
        obj = Worker(0)
        scheduler = obj.vllm_config.scheduler_config
        self.assertEqual(rank.expected_settings(CFG), rank._effective(obj))
        missing = {k: v for k, v in CFG.items() if k != "prefill_chunk"}
        for bad in (missing, dict(CFG, prefill_chunk=True), dict(CFG, chunked_prefill=1)):
            with self.subTest(invalid=bad), self.assertRaises(ValueError):
                rank.expected_settings(bad)
        scheduler.enable_chunked_prefill = False
        scheduler.long_prefill_token_threshold = 0
        disabled = dict(CFG, chunked_prefill=False, prefill_chunk=257)
        with patch.object(rank, "identity", where):
            result = rank.dispatch(obj, "attach", SID, (contract(disabled), None))
            try:
                actual = result["base"]["settings"]
                self.assertNotIn("prefill_chunk", actual)
                self.assertNotIn("batch", actual)
                self.assertEqual(
                    actual, rank.expected_settings(dict(missing, chunked_prefill=False))
                )
                scheduler.long_prefill_token_threshold = False
                with self.assertRaises(ValueError):
                    rank.dispatch(obj, "state", SID, ())
            finally:
                rank.dispatch(obj, "abort", SID, ("fixture",))

    def test_unrelated_patch_is_not_removed(self):
        obj = Worker(0)
        spec = contract(dict(CFG, chunked_prefill=True))
        with patch.object(rank, "identity", where):
            wrapper = NS(worker=obj)
            rank.dispatch(wrapper, "attach", SID, (spec, None))
            self.assertNotIn("execute_model", vars(wrapper))
            rank.dispatch(wrapper, "abort", SID, ("other",))
            self.assertIn("execute_model", vars(obj))
            obj.execute_model = other = lambda: None
            with self.assertRaisesRegex(ValueError, "rollback"):
                rank.dispatch(wrapper, "abort", SID, ("fixture",))
            self.assertIs(obj.execute_model, other)
            self.assertNotIn("sample_tokens", vars(obj))

    def test_empty_steps_are_audited_and_review_failure_detaches(self):
        engine = probe._Engine(NS(step=lambda: []), SID)
        examined = []

        def guard():
            examined.append(len(engine.calls))
            if len(examined) == 2:
                raise ValueError("state changed")

        with self.assertRaisesRegex(ValueError, "state changed"):
            with engine.watch_steps(guard) as checked:
                self.assertFalse(checked())
                engine.pending["request"] = 0
                self.assertEqual(engine.step(), [])
                self.assertTrue(checked())
                with self.assertRaisesRegex(ValueError, "active step audit"):
                    engine.clear()
                engine.step()
        self.assertEqual(examined, [1, 2])
        self.assertFalse(checked())
        self.assertIsNone(engine._on_step)

    def test_internal_id_binding_and_list_cancellation(self):
        rid = SID + ":0123456789abcdef0123456789abcdef:" + digest("message")
        cancelled = []
        for actual in (rid + "-1234ad29", rid + "-foreign"):
            engine = probe._Engine(
                NS(add_request=lambda *args: actual, abort_request=cancelled.extend),
                SID,
            )
            if actual.endswith("foreign"):
                with self.assertRaisesRegex(ValueError, "foreign request"):
                    engine.add_request(rid, {"prompt_token_ids": [5, 7]})
            else:
                self.assertEqual(engine.add_request(rid, {"prompt_token_ids": [5, 7]}), actual)
                self.assertEqual(engine.internal, {actual: rid})
            engine.abort_request(rid)
        self.assertEqual(cancelled, [rid, rid])

    def test_reject_async_scheduler_and_deferred_counts(self):
        worker = Worker(0)
        worker.vllm_config.scheduler_config.async_scheduling = True
        with self.assertRaisesRegex(ValueError, "synchronous"):
            rank._effective(worker)
        with self.assertRaisesRegex(ValueError, "deferred"):
            rank._sample(object())


if __name__ == "__main__":
    unittest.main()
