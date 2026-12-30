"""Memory-only worker lifecycle, with synthetic steps and no device/service imports."""

from copy import deepcopy
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import switch_rewrite_engine_cases as base
from switch_rewrite_metrics_cases import sample_plan
from switch_rewrite_vllm_cases import sampling

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rank_runtime as runtime
    from switch_trial import digest


PATCH = digest("local test extension")


class Worker:
    def __init__(self, owner, rank):
        self.owner, self.rank = owner, rank
        self.patch = None
        self.log, self.steps = [], []
        self.activation = digest(["worker activation", rank, owner.sid])

    def state(self):
        return dict(
            rank=self.rank,
            replica=0,
            stage=0,
            lane=self.rank,
            sample_sha256=self.owner.sid,
            patch_sha256=self.patch,
            state_sha256=digest(["state", self.rank, self.patch]),
            arm_sha256=digest(self.owner.arm),
            settings_sha256=base.engine.settings(self.owner.cfg, True),
            quiescent=not self.owner.pending,
            activation_sha256=self.activation,
        )

    def enable_patch(self, pin):
        self.log.append("enable")
        self.patch = pin
        if self.rank == 1 and self.owner.fault == "partial":
            raise RuntimeError("half installed")
        if self.owner.fault == "noop":
            self.patch = None

    def disable_patch(self):
        self.log.append("disable")
        if self.rank == 1 and self.owner.fault == "undo":
            raise RuntimeError("rollback failed")
        if self.owner.fault != "dirty":
            self.patch = None

    def record(self, slots, start, end):
        self.steps.append(dict(start_ns=start, end_ns=end, slots=deepcopy(slots)))

    def read_execution(self, index):
        self.log.append("read")
        mark = self.owner.fault if self.rank == 1 else None
        if mark == "reader":
            raise RuntimeError("missing rank")
        if mark == "buffer":
            for slot in self.steps[-1]["slots"]:
                slot[-1] = 1
            # Same total as [1, 2], but actual worker emissions are [1, 1, 1].
            self.steps.append(deepcopy(self.steps[-1]))
        if mark == "late":
            self.steps[0]["end_ns"] = time.perf_counter_ns()
        return dict(
            sample_sha256=self.owner.sid,
            group_index=index,
            activation_sha256=digest("stale") if mark == "stale" else self.activation,
            rank=dict(
                rank=self.rank,
                replica=0,
                stage=0,
                lane=self.rank,
                inputs_sha256=self.inputs,
                steps=self.steps,
            ),
        )

    def release(self):
        self.log.append("release")
        if self.rank == 0 and self.owner.fault == "release":
            raise RuntimeError("worker lost")
        return dict(
            rank=self.rank,
            sample_sha256=self.owner.sid,
            activation_sha256=self.activation,
            release_sha256=digest(["exit", self.rank, self.owner.sid]),
            released=True,
            peak_bytes=20 + self.rank,
        )


class Session:
    stop_ids = [2]
    sampling_factory = staticmethod(sampling)

    def __init__(self, name, sid, fault, mtp):
        self.sid, self.fault = sid, fault
        self.arm = dict(sample_plan()["arms"][name], devices=2)
        self.cfg = dict(base.CFG, mtp=mtp)
        self.pending = {}
        self.engine = self
        self.members = [Worker(self, i) for i in range(2)]
        self.closed, self.launched, self.aborts, self.calls = False, False, [], 0

    def launch(self):
        self.launched = True
        if self.fault == "launch":
            raise RuntimeError("launch failed")

    def workers(self):
        return self.members

    def state(self):
        return dict(
            arm=self.arm,
            config=self.cfg,
            chunked_prefill=True,
            sample_sha256=self.sid,
            measurement_purpose="benchmark",
            prefix_cache=False,
            profiling=False,
            apply_chat_template=False,
            add_special_tokens=False,
            released=False,
            quiescent=not self.pending,
        )

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(text.encode())

    def has_unfinished_requests(self):
        return bool(self.pending)

    def add_request(self, rid, prompt, params):
        self.pending[rid] = prompt["prompt_token_ids"]

    def abort_request(self, rid):
        self.aborts.append(rid)
        self.pending.pop(rid)

    def step(self):
        begin = time.perf_counter_ns()
        done = self.calls == 1
        self.calls += 1
        if self.fault == "step":
            raise RuntimeError("scheduler interrupted")
        if self.fault == "drift":
            self.cfg["batch"] += 1
        draft = self.cfg["mtp"] if done else 0
        slots, inputs, outputs = [], [], []
        for i, (rid, ids) in enumerate(self.pending.items()):
            inputs.append([i, rid.split(":")[-1], digest(ids)])
            slots.append([i, 0 if done else len(ids), draft, 1 + draft])
            tokens = [43] + ([44] * draft + [2] if done else [])
            out = SimpleNamespace(
                index=0, text="ok", token_ids=tokens, finish_reason="stop" if done else None
            )
            outputs.append(
                SimpleNamespace(
                    request_id=rid,
                    prompt_token_ids=ids,
                    num_cached_tokens=0,
                    outputs=[out],
                    finished=done,
                )
            )
        end = time.perf_counter_ns()
        for worker in self.members:
            worker.inputs = digest(inputs)
            worker.record(slots, begin, end)
        if done:
            self.pending.clear()
        return outputs

    def release(self):
        self.closed = True
        return dict(sample_sha256=self.sid, quiescent=not self.pending, released=True)


class RankRuntime(unittest.TestCase):
    def exercise(self, *, fault=None, mtp=0, pin=None, names=("new_optimized",)):
        harness = base.EngineAdapter()
        harness.setUp()
        self.owners, self.logs = [], []
        self.audit = harness.logs
        p = harness.plan["preflight"]
        for name, cfg in p["profiles"]["configs"].items():
            cfg["mtp"] = mtp
            p["settings_sha256"][name] = base.engine.settings(cfg, True)

        def open_session(name, sid):
            owner = Session(name, sid, fault, mtp)
            self.owners.append(owner)
            return owner

        harness.kw["factory"] = runtime.make_factory(
            open_session, patch_sha256=pin, journal=self.logs.append
        )
        return harness.exercise(names=names)

    def test_native_default_and_real_collector(self):
        arm = self.exercise()
        self.assertEqual(arm["peak_bytes"], [20, 21])
        self.assertEqual(len(arm["groups"][0]["execution"]["ranks"]), 2)
        self.assertTrue(self.owners[0].closed)
        for w in self.owners[0].members:
            self.assertEqual(w.log, ["read", "release"])

    def test_patched_candidate_only_and_observed_speculative_step(self):
        arm = self.exercise(pin=PATCH, mtp=1, names=("old_best", "new_native", "new_optimized"))
        self.assertEqual(len(self.logs), 3)
        for i, owner in enumerate(self.owners):
            for worker in owner.members:
                self.assertIsNone(worker.patch)
                self.assertEqual(
                    worker.log,
                    ["enable", "read", "disable", "release"] if i == 2 else ["read", "release"],
                )
        for row in arm["groups"][0]["requests"]:
            self.assertEqual(row["answer_sha256"], digest([43, 44, 2]))
            self.assertEqual(len(row["visible_ns"]), 3)
        self.assertEqual(self.logs[2]["active"][1]["patch_sha256"], PATCH)

    def test_reject_invalid_trajectory_and_always_release_other_workers(self):
        for fault in (
            "launch",
            "partial",
            "noop",
            "step",
            "drift",
            "reader",
            "buffer",
            "stale",
            "late",
            "dirty",
            "undo",
            "release",
        ):
            with self.subTest(fault=fault):
                with self.assertRaises((ValueError, RuntimeError)):
                    self.exercise(fault=fault, pin=PATCH, mtp=1)
                owner = self.owners[0]
                self.assertTrue(owner.closed)
                self.assertEqual(len(self.logs[0]["exits"]), 2)
                for worker in owner.members:
                    self.assertEqual(worker.log.count("release"), 1)
                    if fault != "launch":
                        self.assertIn("disable", worker.log)
                if fault in ("drift", "step"):
                    self.assertEqual(len(owner.aborts), 5)
                self.assertFalse(any(r["completed"] for r in self.audit))

    def test_no_session_created_at_factory_construction(self):
        def forbidden(*args):
            self.fail("unexpected launch")

        create = runtime.make_factory(forbidden)
        with self.assertRaises(ValueError):
            create("other", digest(0))
        with self.assertRaises(ValueError):
            runtime.make_factory(forbidden, patch_sha256="0" * 64)


if __name__ == "__main__":
    unittest.main()
