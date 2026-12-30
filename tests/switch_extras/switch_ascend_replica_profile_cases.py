"""Spawn real CPU frontends and rank processes with synthetic schedules and CSVs."""

from copy import deepcopy
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import switch_ascend_replica_probe_cases as joined

fx, engines, host, digest = joined.fx, joined.engines, joined.host, joined.digest
with patch.object(sys, "path", [engines.SCRIPTS, *sys.path]):
    import switch_ascend_profile_worker as backend
    import switch_ascend_replica_profile as multi
    import switch_cycle_profile as bridge
    import switch_joint as joint
    import switch_reprofile as rp
    import switch_reprofile_incident as incident

PROMPTS = [[1, 2, 3, 4, 5], [6, 7], [8, 9, 10]]
IDENTITY = digest("profile-fixture")


class Runner:
    def __init__(self, root, global_rank):
        self.root, self.rank = root, global_rank
        self.tick, self.events = 0, []

    def execute_model(self, schedule):
        self.tick += 1
        self.events.append(fx._process_clock())
        # A sequential call cannot pass this rendezvous.
        self.root.joinpath(f"{self.tick}-{self.rank}").touch()
        joined._wait(lambda: all(self.root.joinpath(f"{self.tick}-{i}").exists() for i in range(4)))

    def sample_tokens(self):
        return [1]


class Worker(fx.Worker):
    def __init__(self, rank, info):
        super().__init__(rank)
        root, options, offset = info
        self.vllm_config = engines._config(options)
        self.model_runner = Runner(root, offset + rank)


class Capture:
    def __init__(self, folder, index, runner):
        self.folder, self.index, self.runner = Path(folder), index, runner

    def __enter__(self):
        self.runner.events.clear()
        return self

    def step(self):
        pass

    def __exit__(self, *exc):
        rows = ["Device_id,Rank ID,Kernel Name,Kernel Type,Start Time(ns),Duration(ns),synthetic"]
        rows.extend(
            f"{self.index},{self.index},MatMul,AI_CORE,{t},1,true" for t in self.runner.events
        )
        self.folder.joinpath("kernel_details.csv").write_text("\n".join(rows))


def _rank(pipe, index, info):
    observed = fx.where

    def where(w):
        return dict(observed(w), world=info[1]["tensor_parallel_size"])

    def create(*args):
        nonlocal obj
        obj = Worker(*args)
        return obj

    obj = None
    profiler = NS(
        ProfilerActivity=NS(CPU=1, NPU=2),
        tensorboard_trace_handler=lambda f, **kw: f,
        profile=lambda **kw: Capture(kw["on_trace_ready"], index, obj.model_runner),
    )
    with (
        patch.object(fx, "Worker", create),
        patch.object(fx, "where", where),
        patch.object(backend, "_clock", return_value=fx.CLOCK),
        patch.object(
            backend,
            "time",
            NS(
                time_ns=fx._process_clock,
                perf_counter_ns=fx._process_clock,
                monotonic_ns=time.monotonic_ns,
            ),
        ),
        patch.object(backend, "_backend", return_value=(NS(synchronize=lambda: None), profiler)),
    ):
        fx._child(pipe, index, info)


def _run(worker, inputs):
    worker.model_runner.execute_model(inputs)
    worker.model_runner.sample_tokens()


class Frontend(joined.Frontend):
    worker_sources = dict(worker=fx.rank._file(Worker), runner=fx.rank._file(Runner))

    def __init__(self, args, job):
        self.vllm_config = engines._config(vars(args))
        self.log_stats = False
        self.engine_core = self
        self.pending, self.members, self.batch_queue = {}, [], []
        self.limits, self.computed = {}, {}
        self.chunk = args.long_prefill_token_threshold
        ctx = multiprocessing.get_context("spawn")
        tp = args.tensor_parallel_size
        offset = job.get("partition", {}).get("replica", 0) * tp
        info = (Path(args.model) / f"group-{tp}", job["options"], offset)
        info[0].mkdir(exist_ok=True)
        for i in range(tp):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_rank, args=(child, i, info))
            p.start()
            child.close()
            self.members.append((p, parent))

    def add_request(self, rid, prompt, params):
        self.limits[rid], self.computed[rid] = params.max_tokens, 0
        return super().add_request(rid, prompt, params)

    def step(self):
        first = not any(self.computed[rid] for rid in self.pending)
        schedule = fx.schedule(self.pending, first)
        schedule.scheduled_cached_reqs = NS(
            req_ids=[] if first else [rid + "-1234ad29" for rid in self.pending],
            num_computed_tokens=[] if first else [self.computed[rid] for rid in self.pending],
            resumed_req_ids=set(),
        )
        schedule.scheduled_spec_decode_tokens = {}
        for rid, ids in self.pending.items():
            left = len(ids) - self.computed[rid]
            take = min(self.chunk or len(ids), left) if left > 0 else 1
            self.computed[rid] += take
            schedule.num_scheduled_tokens[rid + "-1234ad29"] = take
        schedule.total_num_scheduled_tokens = sum(schedule.num_scheduled_tokens.values())
        self.collective_rpc(_run, args=(schedule,), timeout=15)
        rows = []
        for rid, ids in list(self.pending.items()):
            emitted = self.computed[rid] - len(ids) + 1
            if emitted <= 0:
                continue
            done = emitted == self.limits[rid]
            rows.append(
                NS(
                    request_id=rid,
                    prompt_token_ids=ids,
                    num_cached_tokens=0,
                    finished=done,
                    outputs=[
                        NS(
                            index=0,
                            token_ids=[1] * emitted,
                            text="",
                            stop_reason=None,
                            finish_reason="length" if done else None,
                        )
                    ],
                )
            )
            if done:
                del self.pending[rid]
        return rows


def _child(pipe, job):
    def start(args, *, enable_multiprocessing):
        assert enable_multiprocessing is False
        return Frontend(args, job)

    assert job["image"]["test"] is True
    with patch.object(engines._CpuEngine, "from_engine_args", side_effect=start):
        engines._cpu_child(pipe, dict(job, fixture=True))


class Profiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for context in (
            patch.object(sys, "path", [engines.SCRIPTS, str(Path(__file__).parent), *sys.path]),
            patch.object(host.launch, "sys", NS(platform="linux")),
            patch.object(host.launch, "_child", _child),
            patch.object(host.probe, "clock_domain", return_value=fx.CLOCK),
            patch.object(backend, "_clock", return_value=fx.CLOCK),
            patch.dict(
                os.environ,
                ASCEND_VISIBLE_DEVICES=joined.PHYSICAL,
                ASCEND_RT_VISIBLE_DEVICES=joined.VISIBLE,
                VLLM_DP_SIZE="1",
                VLLM_DP_RANK="0",
                VLLM_DP_RANK_LOCAL="0",
            ),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.cfg = dict(
            fx.CFG,
            tp=2,
            dp=2,
            mtp=0,
            max_num_seqs=16,
            max_num_batched_tokens=512,
            kv_cache_gib=1,
            graph=0,
        )
        self.meter = engines._Meter(
            dict(
                scope="ascend",
                resources=joined.RESOURCES,
                expires_unix_ns=time.time_ns() + 90 * 10**9,
            )
        )

    def collect(self, dp, *, fault=False, expected_status="compared"):
        cfg = dict(self.cfg, tp=4 // dp, dp=dp)
        run = "baseline" if dp == 1 else "reprofile"
        self.meter.active = dict(purpose=run, grant_sha256=digest(self.meter.grant))
        pin = sha256(Path(engines.__file__).read_bytes()).hexdigest()
        image = dict(
            test=True,
            versions=dict(python=sys.version.split()[0], vllm_ascend="0.30.0"),
            sources=dict(engine=pin, args=pin),
        )

        def launch(name, settings, chunk):
            self.assertEqual((name, settings, chunk), ("new_native", cfg, True))
            base = host._launch(
                self.meter,
                root=self.root,
                options=host.launch.engine_args(self.root, cfg, True, 4),
                image=image,
                physical=joined.PHYSICAL,
                visible=joined.VISIBLE,
                stops=[2],
                timeout=20,
                coordinated_dp=dp > 1,
            )
            self.engine = base
            self.addCleanup(base.close)
            return base

        self.meter.profile = lambda owner, sid: owner
        runtime = NS(
            start=launch,
            billing=self.meter,
            profiles=PROMPTS,
            target_replicas=True,
            profile_inputs_sha256=digest(PROMPTS),
            native=IDENTITY,
            timeout=30,
            pins=dict(worker=fx.rank._file(Worker), runner=fx.rank._file(Runner)),
        )
        journal = []
        hooks = bridge.bind(
            lambda name, settings: host.Runtime.open_profile(runtime, name, settings),
            run_id=run,
            identity_sha256=IDENTITY,
            expected_ranks=4,
            journal=journal.append,
        )
        with hooks["profile_activation"](cfg) as proof:
            if fault is True:
                # The two replicas retain the same aggregate count. A swapped
                # warmup distribution must fail before starting the profiler.
                for rank, worker in enumerate(hooks["profile_step"].workers):
                    read = worker.read_window
                    worker.read_window = lambda index, read=read, rank=rank: dict(
                        read(index), tokens=2 if rank < 2 else 8
                    )
            elif fault:
                # Both TP groups overlap locally and even the two envelopes overlap.
                # No instant belongs to all four workers.
                origin = {}

                def stagger(read, rank, index):
                    row = read(index)
                    if row["phase"] != fault:
                        return row
                    base = origin.setdefault(index, row["start_ns"])
                    a, b = [(0, 6), (5, 11), (7, 13), (8, 14)][rank]
                    return dict(row, start_ns=base + a, end_ns=base + b)

                for rank, worker in enumerate(hooks["profile_step"].workers):
                    read = worker.read_window
                    worker.read_window = lambda index, read=read, rank=rank: stagger(
                        read, rank, index
                    )
                first = hooks["profile_step"].workers[0]
                stop = first.stop_capture

                def fail_export():
                    try:
                        stop()
                    except ValueError:
                        pass
                    raise OSError("private export failure")

                first.stop_capture = fail_export
            params = dict(
                run_id=run,
                identity_sha256=IDENTITY,
                treatment_sha256=digest(cfg),
                step=hooks["profile_step"],
                capture=hooks["profile_capture"],
            )
            if dp > 1 and not fault:
                paired = rp.reprofile(self.root / "baseline", self.root / run, **params)
                self.assertEqual(paired["status"], expected_status, paired)
                result = json.loads((self.root / run / "receipt.json").read_bytes())
                self.assertEqual(paired["after_sha256"], result["receipt_sha256"])
            else:
                result = rp.collect(self.root / run, expected_ranks=4, **params)
        self.assertTrue(proof["released"])
        self.assertEqual(len(journal[0]["releases"]), 5)
        self.assertTrue(self.engine.closed)
        if dp > 1:
            self.assertEqual(self.engine.release_status, [True, True])
            self.assertTrue(all(not e.proc.is_alive() for e in self.engine.engines))
        incident._collector(
            dict(
                collector=result,
                collector_sha256=result["receipt_sha256"],
                stage="release",
                run_id=run,
                runtime_sha256=IDENTITY,
                treatment_sha256=digest(cfg),
                devices=4,
            )
        )
        if fault:
            self.assertEqual(result["status"], "failed")
            if fault is True:
                self.assertEqual(result["stage"], "warmup")
                self.assertEqual(journal[0]["exports"], [])
                self.assertNotIn("overlap_failure", result)
                self.assertNotIn("overlap_failure_sha256", journal[0])
                return
            self.assertEqual(result["stage"], fault)
            self.assertEqual(result["error_type"], "ValueError")
            failure = rp.verify_overlap_failure(result)
            self.assertEqual(failure["layout"], journal[0]["layout"])
            self.assertEqual(journal[0]["overlap_failure_sha256"], digest(failure))
            self.assertEqual(result, json.loads((self.root / run / "receipt.json").read_bytes()))
            with self.assertRaisesRegex(ValueError, "failed collection"):
                rp._read(self.root / run)
            return result
        self.assertEqual(result["status"], "collected", result)
        self.assertEqual(result, rp._read(self.root / run))
        self.assertEqual(result["layout"], journal[0]["layout"])
        return result

    def test_paired_uneven_real_process_captures_and_tamper(self):
        before, after = self.collect(1), self.collect(2)
        self.assertEqual([r["tokens"] for r in before["windows"][2]], [10] * 4)
        self.assertEqual([r["tokens"] for r in after["windows"][2]], [8, 8, 2, 2])
        self.assertEqual([r["tokens"] for r in after["windows"][3]], [2, 2, 1, 1])
        self.assertEqual([r["physical"] for r in after["layout"]["ranks"]], joined.RESOURCES)
        self.assertEqual([r["local_rank"] for r in after["layout"]["ranks"]], [0, 1, 0, 1])
        pair = rp.pair(self.root / "baseline", self.root / "reprofile")
        self.assertEqual(pair["status"], "compared", pair)
        self.assertTrue(pair["synthetic"])
        # Re-sign the corrupted export in the double. Rejection must come from
        # the worker identity and time checks, even before receipt comparison.
        raw = self.root / "reprofile" / "raw"
        path = raw / "rank-2" / "kernel_details.csv"
        content = path.read_bytes()
        start = after["windows"][2][2]["start_ns"]
        first_end = after["windows"][2][2]["end_ns"]
        overlaps_next = after["windows"][3][2]["end_ns"] - start
        self.assertGreater(overlaps_next, first_end - start)
        for data, error in (
            (content.replace(b"0,0,MatMul", b"0,2,MatMul"), "wrong worker rank"),
            (content + f"\n0,0,MatMul,AI_CORE,{start},{overlaps_next},true".encode(), "crosses"),
        ):
            path.write_bytes(data)
            proofs = deepcopy(after["exports"])
            proofs[2]["csv_sha256"] = sha256(data).hexdigest()
            with self.assertRaisesRegex(ValueError, error):
                rp._analyze(
                    raw, after["plan"], after["windows"], layout=after["layout"], exports=proofs
                )
        path.write_bytes(content)
        for change in (
            lambda x: x["windows"][2][2].update(tokens=8),
            lambda x: x["layout"]["ranks"][2].update(physical=4),
            lambda x: x["exports"][3].update(steps_sha256=digest("stale")),
            lambda x: x["windows"][0][3].update(start_ns=x["windows"][0][0]["end_ns"]),
            lambda x: x["layout"].update(grant_sha256=digest("another grant")),
            lambda x: x["layout"].update(lease_sha256=before["layout"]["lease_sha256"]),
            lambda x: x["layout"]["prompts"].reverse(),
            lambda x: x.pop("layout"),
        ):
            record = deepcopy(after)
            change(record)
            record.pop("receipt_sha256")
            record["receipt_sha256"] = digest(record)
            (self.root / "reprofile" / "receipt.json").write_text(json.dumps(record))
            self.assertEqual(
                rp.pair(self.root / "baseline", self.root / "reprofile")["status"], "failed"
            )

    def test_reject_idle_cached_delayed_speculative_and_local_overflow(self):
        multi.validate(self.cfg, PROMPTS)
        for change in (
            dict(dp=4),
            dict(pp=2),
            dict(prefix_cache=1),
            dict(mtp=1),
            dict(max_num_seqs=1),
            dict(max_num_batched_tokens=6),
        ):
            with self.assertRaises(ValueError):
                multi.validate(dict(self.cfg, **change), PROMPTS)

    def test_partial_emission_mixed_tail_and_synchronized_warmup(self):
        self.cfg["prefill_chunk"] = 2
        before, after = self.collect(1), self.collect(2)
        for receipt in (before, after):
            phases = [step[0]["phase"] for step in receipt["windows"]]
            self.assertEqual(
                phases, ["warmup"] * 4 + ["prefill", "mixed", "mixed"] + ["decode"] * 4
            )
        self.assertEqual(
            before["windows"][4][0]["slots"], [[0, 2, 2, 0], [0, 2, 2, 1], [0, 2, 2, 0]]
        )
        self.assertEqual(after["windows"][3][0]["slots"], [[5, 1, 0, 2], [4, 1, 0, 3]])
        self.assertEqual(after["windows"][3][2]["slots"], [[4, 1, 0, 4]])
        # All three counts are one, but the first request still has a prefill tail.
        self.assertEqual(after["windows"][6][0]["slots"], [[4, 1, 1, 1], [3, 1, 0, 2]])
        self.assertEqual(after["windows"][6][2]["slots"], [[3, 1, 0, 3]])

    def test_empty_first_step_and_two_pure_prefills(self):
        self.cfg["prefill_chunk"] = 1
        receipt = self.collect(1)
        windows = receipt["windows"]
        self.assertEqual(windows[0][0]["slots"], [[0, 1, 1, 0]] * 3)
        self.assertEqual(windows[6][0]["slots"], [[0, 1, 1, 0]] * 3)
        self.assertEqual([w[0]["phase"] for w in windows[6:9]], ["prefill", "prefill", "mixed"])

    def _cross_mode(self, first, second):
        self.cfg["prefill_chunk"] = first
        before = self.collect(1)
        self.cfg["prefill_chunk"] = second
        after = self.collect(2, expected_status="inconclusive")
        pair = rp.pair(self.root / "baseline", self.root / "reprofile")
        self.assertEqual(pair["status"], "inconclusive")
        self.assertIs(pair["aligned_steps"], False)
        self.assertIsNone(pair["shifted"])
        self.assertIsNone(pair["fraction_delta"])
        self.assertIsNone(pair["phases"]["mixed"]["before" if first > second else "after"])
        contrast = joint.contrast(before["profile"], after["profile"])
        self.assertIs(contrast["aligned_steps"], False)
        self.assertIsNone(contrast["delta_fraction"])
        self.assertFalse(contrast["causal_gain_proven"])

    def test_single_to_chunked_preserves_uncertainty(self):
        self._cross_mode(64, 2)

    def test_chunked_to_single_preserves_uncertainty(self):
        self._cross_mode(2, 64)

    def test_worker_rejects_restarted_or_misaligned_one_token_tail(self):
        names = ["long", "short"]
        cfg = dict(self.cfg, prefill_chunk=2, dp=1)
        local = backend._Local.__new__(backend._Local)
        local.lengths = [5, 2]
        local.chunk_plan = multi.chunks.build(local.lengths, cfg)
        local.scheduled = local.requests = names
        out = NS(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=NS(
                req_ids=names, num_computed_tokens=[4, 3], resumed_req_ids=set()
            ),
            scheduled_spec_decode_tokens={},
            num_scheduled_tokens=dict.fromkeys(reversed(names), 1),
            total_num_scheduled_tokens=2,
        )

        def verify(step):
            return local._chunk_slots(step, fx.rank._scheduler(step), 6)

        self.assertEqual(verify(out), [[4, 1, 1, 1], [3, 1, 0, 3]])
        for mutate in (
            lambda x: x.scheduled_cached_reqs.num_computed_tokens.reverse(),
            lambda x: x.scheduled_cached_reqs.num_computed_tokens.pop(),
            lambda x: x.scheduled_cached_reqs.num_computed_tokens.__setitem__(0, 4.0),
            lambda x: x.scheduled_cached_reqs.resumed_req_ids.add("long"),
            lambda x: delattr(x.scheduled_cached_reqs, "resumed_req_ids"),
            lambda x: setattr(x, "preempted_req_ids", {"short"}),
            lambda x: x.scheduled_spec_decode_tokens.update(short=[7]),
        ):
            step = deepcopy(out)
            mutate(step)
            with self.subTest(step=step), self.assertRaises(ValueError):
                verify(step)

    def test_frontend_rejects_wrong_partial_reply_and_early_finish(self):
        owner = multi.profile.Session.__new__(multi.profile.Session)
        owner.pending = dict(long=(1, 2, 3, 4, 5), short=(6, 7))
        owner.limits = dict(long=129, short=129)
        owner.frame = [[2, 2, 2, 0], [2, 1, 0, 2]]
        owner.generated = dict(short=(9,))
        row = NS(
            request_id="short",
            prompt_token_ids=[6, 7],
            num_cached_tokens=0,
            finished=False,
            outputs=[NS(index=0, finish_reason=None, token_ids=[9, 8])],
        )
        for change in (
            dict(request_id="long"),
            dict(num_cached_tokens=1),
            dict(finished=True),
            dict(outputs=[]),
            dict(outputs=[NS(index=0, finish_reason=None, token_ids=[9])]),
            dict(outputs=[NS(index=0, finish_reason=None, token_ids=[7, 8])]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                owner._accept_chunk([NS(**dict(vars(row), **change))])
        for rows in ([], [row, row]):
            with self.assertRaises(ValueError):
                owner._accept_chunk(rows)
        owner._accept_chunk([row])
        self.assertEqual(owner.generated, {"short": (9, 8)})

    def test_bad_warmup_partition_releases_all_frontends(self):
        self.collect(2, fault=True)

    def test_replica_skew_in_warmup_is_not_an_export(self):
        raw = self.collect(2, fault="warmup")
        proof = raw["overlap_failure"]
        self.assertEqual(raw["completed_steps"], 0)
        self.assertEqual(len(proof["windows"]), 1)
        self.assertNotIn("cleanup_error_type", proof)

    def test_replica_skew_in_mixed_step_replays_the_failed_prefix_only(self):
        self.cfg["prefill_chunk"] = 2
        raw = self.collect(2, fault="mixed")
        self.assertEqual(raw["completed_steps"], 5)
        proof = raw["overlap_failure"]
        self.assertEqual(proof["cleanup_error_type"], "OSError")
        self.assertNotIn("private export", json.dumps(raw))
        self.assertEqual(len(proof["windows"]), 6)
        self.assertNotIn("profile", raw)
        with self.assertRaisesRegex(ValueError, "do not overlap"):
            rp._check_rows(raw["plan"], proof["windows"], layout=proof["layout"], complete=False)
        for edit in (
            dict(stage="decode"),
            dict(completed_steps=6),
            dict(error_type="OSError"),
            dict(status="collected"),
            dict(deployment_permitted=True),
            dict(profile={}),
        ):
            changed = dict(raw, **edit)
            changed.pop("receipt_sha256")
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                rp.verify_overlap_failure(dict(changed, receipt_sha256=digest(changed)))
        for change in (
            lambda x: x["layout"]["ranks"][0].update(physical=99),
            lambda x: x["layout"]["prompts"].reverse(),
            lambda x: x["windows"][0][1].update(tokens=1),
            lambda x: x["windows"][-1][1]["slots"][0].__setitem__(1, 0),
            lambda x: x["windows"][-1][1].update(run_id="other"),
            lambda x: x["windows"][-1][1].update(start_ns=x["windows"][-1][0]["end_ns"]),
            lambda x: x["windows"][-1][0].update(end_ns=x["windows"][-1][3]["end_ns"]),
            lambda x: x["windows"][-1][0].update(start_ns=x["windows"][-2][0]["start_ns"]),
            lambda x: x["windows"][1].pop(),
            lambda x: x.update(cleanup_error_type="private"),
            lambda x: x.update(plan_sha256=digest("stale")),
            lambda x: x.update(profile={}),
        ):
            changed = deepcopy(raw)
            change(changed["overlap_failure"])
            changed.pop("receipt_sha256")
            changed["receipt_sha256"] = digest(changed)
            with self.subTest(change=change), self.assertRaises(ValueError):
                rp.verify_overlap_failure(changed)
