"""In-memory adapter contract. Never load a model, contact a device or issue a valid receipt."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

from switch_rewrite_metrics_cases import sample_plan

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_capture as capture
    import switch_rewrite_engine as engine
    import switch_rewrite_execution as execution
    from switch_trial import digest


CFG = dict(
    dp=1,
    pp=1,
    tp=2,
    batch=5,
    max_num_seqs=5,
    max_num_batched_tokens=4096,
    prefill_chunk=1024,
    mtp=0,
    prefix_cache=0,
)


class Handle:
    def __init__(self, name, sid, fault):
        self.name, self.sid, self.fault = name, sid, fault
        self.log = []
        self.arm = dict(sample_plan()["arms"][name], devices=2)

    def start(self):
        self.log.append("start")
        if self.fault == "start":
            raise RuntimeError("partial start")
        self.live = dict(
            arm=self.arm,
            config=CFG.copy(),
            chunked_prefill=True,
            sample_sha256=self.sid,
            measurement_purpose="benchmark",
            prefix_cache=False,
            profiling=False,
            apply_chat_template=False,
            add_special_tokens=False,
            released=False,
            quiescent=True,
            ranks=[
                dict(
                    rank=i,
                    replica=0,
                    stage=0,
                    lane=i,
                    before_sha256=digest(["before", i]),
                    activation_sha256=digest([self.sid, "start", i]),
                    sample_sha256=self.sid,
                    arm_sha256=digest(self.arm),
                    settings_sha256=engine.settings(CFG, True),
                    quiescent=True,
                )
                for i in range(2)
            ],
        )
        if self.fault == "model":
            self.arm["model_sha256"] = digest("different model")
        if self.fault == "config":
            self.live["config"]["batch"] += 1
        if self.fault == "chunk":
            self.live["chunked_prefill"] = False
        if self.fault == "alias":
            self.live["ranks"][0]["activation_sha256"] = self.arm["runtime_sha256"]
        if self.fault == "worker":
            self.live["ranks"][1]["settings_sha256"] = digest("different worker settings")
        if self.fault == "stale":
            self.live["ranks"][1]["sample_sha256"] = digest("old sample")
        if self.fault == "missing":
            self.live["ranks"].pop()
        if self.fault == "profile":
            self.live["profiling"] = True
        self.live["activation_sha256"] = digest(self.live)
        if self.fault == "unbound":
            self.live["activation_sha256"] = digest("other launch")
        return self.live

    def generate(self, texts, options, deadline_ns):
        self.log.append("generate")
        if self.fault == "buffer":
            return []
        return self._stream(texts, options, deadline_ns)

    def _stream(self, texts, options, deadline_ns):
        self.live["quiescent"] = False
        try:
            t = time.perf_counter_ns()
            raw = [list(text.encode()) for text in texts]
            keys = options["request_sha256"]
            used = digest([[i, key, digest(raw[i])] for i, key in enumerate(keys)])
            slots = [[i, len(ids), 0, 1] for i, ids in enumerate(raw)]
            end = time.perf_counter_ns()
            if end >= deadline_ns or self.fault == "timeout":
                raise TimeoutError
            self.step = dict(start_ns=t, end_ns=end, slots=slots)
            self.used = used
            for i, ids in enumerate(raw):
                if self.fault == "drift":
                    self.live["config"]["mtp"] = 1
                yield dict(index=i, token_id=42)
                self.live["config"]["mtp"] = 0
                yield dict(
                    index=i,
                    prompt_sha256=sha256(bytes(ids)).hexdigest(),
                    input_ids=ids if self.fault != "ids" else [0] * len(ids),
                    input_tokens=len(ids),
                    finish="stop",
                    empty=False,
                    cached_tokens=0,
                )
        finally:
            self.log.append("close")
            self.live["quiescent"] = True

    def read_execution(self, index):
        self.log.append("read")
        if self.fault == "reader":
            raise RuntimeError("trace unavailable")
        return dict(
            schema=execution.SCHEMA,
            sample_sha256=self.sid,
            activation_sha256=self.live["activation_sha256"],
            group_index=index + int(self.fault == "index"),
            ranks=[
                dict(
                    rank=i,
                    replica=0,
                    stage=0,
                    lane=1 - i if self.fault == "trace" else i,
                    inputs_sha256=self.used,
                    steps=[self.step],
                )
                for i in range(2)
            ],
        )

    def release(self):
        self.log.append("release")
        if not hasattr(self, "live"):
            return None
        rows = [
            dict(
                rank=i,
                activation_sha256=digest([self.sid, "start", i]),
                released=True,
                after_sha256=digest(["before", i]),
                peak_bytes=20 + i,
                release_sha256=digest([self.sid, "release", i]),
            )
            for i in range(2)
        ]
        if self.fault == "rollback":
            rows[1]["after_sha256"] = digest("dirty")
        if self.fault == "unreleased":
            rows[1]["released"] = False
        if self.fault == "reuse":
            rows[1]["release_sha256"] = rows[0]["release_sha256"]
        if self.fault == "peak":
            rows[0]["peak_bytes"] = True
        if self.fault == "exit":
            rows.pop()
        return dict(
            sample_sha256=self.sid,
            activation_sha256=self.live["activation_sha256"],
            released=True,
            quiescent=True,
            ranks=rows,
        )


class EngineAdapter(unittest.TestCase):
    def setUp(self):
        self.logs = []
        self.handles = []
        self.texts = {digest(i): "sample " + str(i) for i in range(5)}
        tokens = dict(
            vocab_size=256,
            requests={
                k: dict(input_tokens=len(v), input_ids_sha256=digest(list(v.encode())))
                for k, v in self.texts.items()
            },
        )
        arms = sample_plan()["arms"]
        for arm in arms.values():
            arm["devices"] = 2
        config = dict(configs={name: CFG.copy() for name in arms}, old={}, new={})
        self.plan = dict(
            scope="offline_engine",
            arms=arms,
            temperature=0,
            max_tokens=8,
            seed=0,
            ignore_eos=False,
            prompts={k: sha256(v.encode()).hexdigest() for k, v in self.texts.items()},
            preflight=dict(
                engine_inputs_checked=True,
                tokens=dict(old=tokens, new=tokens),
                profiles=config,
                settings_sha256={k: engine.settings(CFG, True) for k in arms},
            ),
        )
        self.kw = dict(
            plan=self.plan,
            task_sha256=digest("fixture task"),
            task_manifest={},
            price={},
            limit_ns=12345,
            factory=self.factory,
            audit=self.logs.append,
        )
        self.fault = None

    def factory(self, name, sid):
        handle = Handle(name, sid, self.fault)
        self.handles.append(handle)
        return handle

    def exercise(self, fault=None, names=("new_optimized",)):
        self.fault = fault

        def account(plan, price, limit, **inputs):
            self.assertEqual(limit, 12345)
            self.assertEqual(inputs["task_sha256"], self.kw["task_sha256"])
            inputs["_admission"]["not_before_ns"] = 0
            return dict(eligible_for_review=True, next_section=["front", "batches"])

        def groups(plan, activate, **inputs):
            self.assertEqual(inputs["section"], "batches")
            seen = set()
            for name in names:
                self.assertTrue(all(h.log[-1] == "release" for h in self.handles))
                arm = capture._arm(
                    plan, name, [list(self.texts)], self.texts, activate, seen, 10**9
                )
            return arm

        # Exercise the budget dispatcher and real group checks with a stub
        # account and a tiny schedule incapable of issuing a full receipt.
        with (
            patch.object(engine.budget, "account", side_effect=account),
            patch.object(engine.budget.workload, "collect", side_effect=groups),
        ):
            return engine.collect_next(**self.kw)

    def test_denial_and_incomplete_preflight_never_start(self):
        with patch.object(engine.budget, "account", return_value={"eligible_for_review": False}):
            with self.assertRaisesRegex(ValueError, "no affordable"):
                engine.collect_next(**self.kw)
        for change in (dict(scope="fixture"), dict(scope="cpu_diagnostic"), dict(preflight={})):
            with self.assertRaises(ValueError):
                engine.collect_next(**dict(self.kw, plan=dict(self.plan, **change)))
        with self.assertRaises(ValueError):
            engine.collect_next(**self.kw, activate=Mock())
        self.assertFalse(self.handles)

    def test_real_collector_reads_actual_batch_steps_and_exits(self):
        before = deepcopy(self.plan)
        arm = self.exercise()
        self.assertEqual(self.plan, before)
        self.assertEqual(self.handles[0].log, ["start", "generate", "close", "read", "release"])
        self.assertEqual(arm["peak_bytes"], [20, 21])
        self.assertEqual(len(arm["groups"][0]["requests"]), 5)
        self.assertEqual(arm["activation_sha256"], self.logs[0]["start"]["activation_sha256"])
        self.assertTrue(self.logs[0]["completed"])
        self.assertEqual(self.logs[0]["end"]["sample_sha256"], arm["sample_sha256"])

    def test_every_switch_has_a_new_sample_and_own_cleanup(self):
        names = ["new_native", "new_optimized", "old_best", "new_optimized"]
        self.exercise(names=names)
        self.assertEqual([r["name"] for r in self.logs], names)
        self.assertEqual(len({r["end"]["sample_sha256"] for r in self.logs}), 4)

    def test_every_invalid_activation_and_stream_releases_once(self):
        for fault in (
            "start",
            "model",
            "config",
            "chunk",
            "alias",
            "worker",
            "stale",
            "missing",
            "profile",
            "unbound",
            "drift",
            "ids",
            "reader",
            "index",
            "trace",
            "timeout",
            "buffer",
            "rollback",
            "unreleased",
            "reuse",
            "peak",
            "exit",
        ):
            with self.subTest(fault=fault):
                with self.assertRaises((ValueError, RuntimeError, TimeoutError)):
                    self.exercise(fault)
                self.assertEqual(self.handles[-1].log.count("release"), 1)
                if fault in ("drift", "timeout", "ids"):
                    self.assertIn("close", self.handles[-1].log)
                    self.assertNotIn("read", self.handles[-1].log)
        self.assertTrue(all(not record["completed"] for record in self.logs))

    def test_audit_failure_cannot_create_receipt(self):
        self.kw["audit"] = Mock(side_effect=OSError("audit unavailable"))
        with self.assertRaises(OSError):
            self.exercise()
        self.assertEqual(self.handles[0].log[-1], "release")


if __name__ == "__main__":
    unittest.main()
