"""Live Python streaming callback and cancellation checks using a CPU scheduler fixture."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import switch_ascend_probe_cases as workers

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_probe as probe
    import switch_ascend_probe_worker as rank
    import switch_ascend_screen as screen
    import switch_joint_evidence as evidence
    from switch_trial import digest


SID = digest("cpu screen")


class Engine:
    stop_ids = (2,)

    def __init__(self):
        self.pending = {}
        self.events = []
        self.tids = set()
        self.abort = []
        self.bad = None
        self.hits = 0
        self.members = [workers.Worker(i) for i in range(2)]

    def collective_rpc(self, method, *, args, timeout):
        return [method(NS(worker=worker), *args) for worker in self.members]

    def _thread(self):
        self.tids.add(threading.get_ident())

    def has_unfinished_requests(self):
        self._thread()
        return bool(self.pending)

    def sampling_factory(self, **kw):
        self._thread()
        return NS(**kw, stop=None, output_kind="CUMULATIVE")

    def encode(self, text, *, add_special_tokens):
        self._thread()
        assert add_special_tokens is False
        return list(text.encode())

    def add_request(self, rid, prompt, params):
        self._thread()
        self.events.append(("add", prompt["prompt_token_ids"][0]))
        self.pending[rid] = (prompt["prompt_token_ids"], False)
        if self.bad == "registration":
            raise ValueError("partial registration")
        return rid + "-1234ad29"

    def abort_request(self, rids):
        self._thread()
        self.abort.extend(rids)
        for rid in rids:
            self.pending.pop(rid, None)

    def step(self):
        self._thread()
        self.events.append(("step", len(self.pending)))
        if self.bad == "timeout":
            time.sleep(0.025)
            return []
        rows = []
        for rid, (ids, done) in reversed(tuple(self.pending.items())):
            tokens = [ids[0] + 1] + ([2] if done else [])
            if self.bad == "answer":
                tokens[0] += 1
            if self.bad == "regression" and done:
                tokens[0] += 1
            if self.bad == "prompt":
                ids = [1]
            out = NS(
                token_ids=tokens,
                text="done",
                finish_reason="stop" if done else None,
                stop_reason=2 if done else None,
            )
            rows.append(
                NS(
                    request_id=rid,
                    prompt_token_ids=ids,
                    num_cached_tokens=self.hits,
                    outputs=[out],
                    finished=done,
                )
            )
            if done:
                self.pending.pop(rid)
            else:
                self.pending[rid] = (ids, True)
        return rows


class Streaming(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.case = dict(
            workloads=[
                dict(batch=2, input_tokens=3, output_tokens=5),
                dict(batch=1, input_tokens=4, output_tokens=6),
            ]
        )
        self.prompts = [["abc", "def"], ["time"]]
        self.refs = [
            [
                dict(
                    id=j,
                    prompt_sha256=sha256(text.encode()).hexdigest(),
                    answer_sha256=digest([ord(text[0]) + 1, 2]),
                )
                for j, text in enumerate(group)
            ]
            for group in self.prompts
        ]
        self.policy = dict(references=list(map(digest, self.refs)))

    def session(self, timeout=3):
        return screen.Screen(
            self.engine,
            case=self.case,
            references=self.refs,
            prompts=self.prompts,
            sample_id=SID,
            timeout_s=timeout,
        )

    def batch(self, session):
        return evidence._batch(
            lambda *a: session.stream(0, *a), SID, self.refs[0], self.case["workloads"][0], 3
        )

    def test_all_fixed_submissions_precede_first_step(self):
        with self.session() as arm:
            rows = self.batch(arm)
        scores, _ = evidence._measure(self.case, self.policy, {}, 0, rows, self.refs[0], False)
        self.assertEqual(scores[0][0]["quality"], 1)
        self.assertEqual(self.engine.events, [("add", 97), ("add", 100), ("step", 2), ("step", 2)])
        self.assertEqual(len(self.engine.tids), 1)
        self.assertNotIn(threading.get_ident(), self.engine.tids)
        self.assertFalse(arm.driver.is_alive())

    def test_preflight_refuses_length_and_runtime_refuses_equal_width_id_change(self):
        workload = self.case["workloads"][1]
        workload["input_tokens"] = 4096
        with self.assertRaisesRegex(ValueError, "group 1 slot 0 needs 4096 input tokens, got 4"):
            screen.check_inputs(self.case, self.refs, self.prompts, Engine())
        workload["input_tokens"] = 4
        pins = screen.check_inputs(self.case, self.refs, self.prompts, Engine())
        self.assertEqual(len(pins), 3)
        with self.assertRaisesRegex(ValueError, "incomplete screening"):
            screen.Screen(
                self.engine,
                case=self.case,
                references=self.refs,
                prompts=self.prompts,
                sample_id=SID,
                input_pins={},
            )
        self.engine.encode = lambda text, **kw: [33] * len(text)
        with self.assertRaises((ValueError, RuntimeError)):
            with screen.Screen(
                self.engine,
                case=self.case,
                references=self.refs,
                prompts=self.prompts,
                sample_id=SID,
                input_pins=pins,
            ) as arm:
                self.batch(arm)
        self.assertEqual(self.engine.events, [])
        self.assertIsInstance(arm.failure, ValueError)
        self.assertIn("token IDs differ", str(arm.failure))

    def test_actual_arrival_cache_counts_and_mixed_workloads(self):
        self.case["traffic"] = [
            dict(
                workload_sha256=digest(w),
                concurrency=w["batch"],
                arrivals_ms=[0] * w["batch"],
                cache_hit_rate=1 / w["input_tokens"],
            )
            for w in self.case["workloads"]
        ]
        self.engine.hits = 1
        cfg = dict(concurrency=2, prefix_cache=1, dp=1)
        cold = dict(cfg, prefix_cache=0)
        screen.cache_pair(self.case, cold, cfg)
        with self.assertRaisesRegex(ValueError, "enabled screening arm"):
            screen.cache_pair(self.case, cold, cold)
        with self.session() as arm:
            rows = evidence.arrival.capture(self.case, cfg, SID, self.refs, arm.stream, 3)
        scores, _ = evidence._measure(self.case, self.policy, cfg, None, rows, self.refs, False)
        self.assertEqual([x[0]["cached_tokens"] for x in scores.values()], [2, 1])
        self.assertEqual([len(x) for x in rows], [2, 1])
        self.assertFalse(self.engine.pending)
        proof = dict(
            sample_id=SID,
            rank_proofs={"0": digest("rank")},
            activation=cfg,
            runtime_sha256=digest("engine"),
        )
        screen.archive_cache(digest, "trial", proof, arm, service_sha256=digest("sample"))
        batch = dict(proof, arm="trial", requests=rows, released=True)
        pins = screen.check_inputs(self.case, self.refs, self.prompts, Engine())
        screen.verify_cache(self.case, None, batch, self.refs, inputs=pins)
        with self.assertRaisesRegex(ValueError, "cache binding"):
            screen.verify_cache(self.case, None, dict(batch, arm="control"), self.refs)
        with self.assertRaisesRegex(ValueError, "cache observation"):
            screen.verify_cache(self.case, None, batch, self.refs, inputs={})
        # Identical aggregate rates cannot excuse a switch between individual requests.
        rows[0][0]["cached_tokens"], rows[0][1]["cached_tokens"] = 2, 0
        evidence._measure(self.case, self.policy, cfg, None, rows, self.refs, False)
        with self.assertRaisesRegex(ValueError, "cache observation"):
            screen.verify_cache(self.case, None, batch, self.refs)

    def test_answer_input_drift_timeout_and_registration_fail_closed(self):
        for fault in ("answer", "regression", "prompt", "timeout", "registration"):
            with self.subTest(fault=fault):
                engine = self.engine = Engine()
                engine.bad = fault
                with self.assertRaises((ValueError, RuntimeError)):
                    with self.session(0.01 if fault == "timeout" else 3) as arm:
                        self.batch(arm)
                self.assertFalse(engine.pending or arm.driver.is_alive())
                if fault in ("registration", "prompt"):
                    self.assertTrue(engine.abort)

    def test_joint_collection_keeps_warmup_and_measured_routes(self):
        import switch_arrivals_cases as arrivals

        mixed = arrivals.MixedTraffic()
        mixed.setUp()
        self.addCleanup(mixed.doCleanups)
        f = mixed.configure()
        f.case["space"].update(dp=[1], pp=[1])
        prompts = []
        for i, group in enumerate(f.ref):
            width = f.case["workloads"][i]["input_tokens"]
            f.case["traffic"][i]["cache_hit_rate"] = 1 / width
            texts = [("\0" + str(j)).ljust(width) for j in range(len(group))]
            for ref, text in zip(group, texts):
                ref["prompt_sha256"] = sha256(text.encode()).hexdigest()
            prompts.append(texts)
        f.policy.update(references=list(map(digest, f.ref)), case_sha256=digest(f.case))
        f.space = arrivals.switch_space.enumerate_space(f.case)
        base = mixed.activate

        @contextmanager
        def activate(name, cfg, sid):
            engine = Engine()
            engine.hits = 1
            with base(name, cfg, sid) as proof:
                with screen.Screen(
                    engine, case=f.case, references=f.ref, prompts=prompts, sample_id=sid
                ) as arm:
                    mixed.active = arm
                    yield proof
                screen.archive_cache(digest, name, proof, arm, service_sha256=digest(sid))

        mixed.activate = activate
        receipt = mixed.collect(lambda *args: mixed.active.stream(*args))
        pairs = receipt["cells"][0]["pairs"]
        self.assertTrue(all(len(b["screen_cache"]["slots"]) == 5 for p in pairs for b in p))
        f.plan([receipt])
        del pairs[0][0]["screen_cache"]
        with self.assertRaisesRegex(ValueError, "missing screening cache evidence"):
            f.plan([receipt])

    def test_prompt_digest_and_inactive_session(self):
        arm = self.session()
        with self.assertRaises(ValueError):
            next(arm.stream(0, 0, SID, 10**18, threading.Event()))
        self.prompts[1][0] = "drift"
        with self.assertRaisesRegex(ValueError, "raw screening"):
            self.session()
        self.assertFalse(self.engine.events)

    def test_stale_session_and_cache_refused(self):
        self.engine.hits = 1
        with self.assertRaises(ValueError):
            with self.session() as arm:
                self.batch(arm)
        self.assertFalse(self.engine.pending)


class Quality(unittest.TestCase):
    def setUp(self):
        for obj, name, fn in (
            (probe, "clock_domain", lambda: workers.CLOCK),
            (rank, "clock_domain", lambda: workers.CLOCK),
            (rank, "identity", workers.where),
        ):
            ctx = patch.object(obj, name, fn)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.engine = Engine()
        self.kw = dict(worker_pins=workers.pins(), sample_sha256=SID)
        self.args = dict(**self.kw, patch=workers.Plugin, patch_sha256=digest("qa"))

    def test_quality_undo_even_on_generation_failure(self):
        baseline = probe.inspect_workers(self.engine, **self.kw)
        with self.assertRaises(InterruptedError):
            with probe.quality_patch(self.engine, name="new_optimized", **self.args) as rows:
                self.assertTrue(all(r["patch_sha256"] == digest("qa") for r in rows))
                raise InterruptedError
        after = probe.inspect_workers(self.engine, **self.kw)
        self.assertEqual([r["state_sha256"] for r in baseline], [r["state_sha256"] for r in after])
        self.assertNotEqual(baseline[0]["activation_sha256"], after[0]["activation_sha256"])
        self.assertFalse(
            any(rank._QUALITY in vars(w) or "execute_model" in vars(w) for w in self.engine.members)
        )

    def test_source_control_and_profile_conflicts_rejected(self):
        with self.assertRaises(ValueError):
            with probe.quality_patch(self.engine, name="old_best", **self.args):
                self.fail()
        altered = dict(self.kw, worker_pins=dict(workers.pins(), worker=digest("alternate")))
        with self.assertRaisesRegex(ValueError, "source"):
            probe.inspect_workers(self.engine, **altered)
        self.engine.members[1]._mst_switch_rank_profiler_v1 = True
        with self.assertRaisesRegex(ValueError, "observer"):
            probe.inspect_workers(self.engine, **self.kw)


if __name__ == "__main__":
    unittest.main()
