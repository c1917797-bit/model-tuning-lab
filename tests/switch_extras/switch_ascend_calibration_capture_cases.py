"""Private one-arm cold-start timing with the existing in-memory rank adapter."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_rank_runtime_cases as fx

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_calibration_capture as calibration

digest = fx.digest


class Session(fx.Session):
    def __init__(self, *args):
        super().__init__(*args)
        self.cfg.update(batch=16, max_num_seqs=16)

    def add_request(self, rid, prompt, params):
        if not self.pending:
            self.calls = 0
            for worker in self.members:
                worker.steps = []
        super().add_request(rid, prompt, params)


class Capture(unittest.TestCase):
    def setup_arm(self, name="new_native", fault=None, mtp=0, pin=None):
        self.sample = digest("calibration")
        self.owner = Session(name, self.sample, fault, mtp)
        self.calls = []
        self.logs = []

        def create(n, s):
            self.assertEqual((n, s), (name, self.sample))
            self.calls.append(n)
            return self.owner

        self.factory = fx.runtime.make_factory(create, patch_sha256=pin, journal=self.logs.append)
        self.prompts = [
            [f"independent {width:02d}-{i:02d}" for i in range(width)] for width in (1, 5, 8, 16)
        ]
        slots = [
            [
                dict(
                    id=f"{i}-{j}",
                    prompt_sha256=sha256(text.encode()).hexdigest(),
                    input_ids_sha256=digest(list(text.encode())),
                    input_tokens=len(text.encode()),
                )
                for j, text in enumerate(batch)
            ]
            for i, batch in enumerate(self.prompts)
        ]
        self.c = dict(
            name=name,
            arm=deepcopy(self.owner.arm),
            config=deepcopy(self.owner.cfg),
            chunked_prefill=True,
            slots=slots,
            output_limits=[8] * 4,
            timeout_s=2,
            stop_ids=[2],
            vocab_size=256,
            patch_sha256=pin,
        )
        self.checks = 0

    def guard(self):
        self.checks += 1

    def collect(self, guard=None):
        return calibration.capture(
            self.factory, self.c, self.prompts, self.sample, guard or self.guard
        )

    def test_three_arm_lifecycle_and_exact_worker_data(self):
        for name in ("new_native", "old_best", "new_optimized"):
            with self.subTest(name=name):
                patching = name == "new_optimized"
                pin = fx.PATCH if patching else None
                self.setup_arm(name, mtp=int(patching), pin=pin)
                raw = self.collect()
                self.assertEqual(self.calls, [name])
                self.assertTrue(self.owner.closed)
                self.assertGreater(self.checks, 30)
                self.assertNotIn("independent", json.dumps(raw))
                groups = calibration.verify(self.c, json.loads(json.dumps(raw)), self.sample)
                self.assertEqual([len(g["requests"]) for g in groups], [1, 5, 8, 16])
                self.assertEqual([g["execution"]["group_index"] for g in groups], list(range(4)))
                self.assertTrue(raw["started_ns"] < groups[0]["start_ns"] < raw["released_ns"])
                for member in self.owner.members:
                    self.assertIsNone(member.patch)
                    self.assertEqual(
                        member.log,
                        (["enable"] if patching else [])
                        + ["read"] * 4
                        + (["disable"] if patching else [])
                        + ["release"],
                    )
                self.assertTrue(all(r["patch_sha256"] == pin for r in raw["active_ranks"]))
                self.assertTrue(
                    all(calibration.timing.analyze(g)["status"] == "complete" for g in groups)
                )

    def test_replay_rejects_rebinding_order_forged_ids_time_and_rank_release(self):
        self.setup_arm("new_optimized", pin=fx.PATCH)
        raw = self.collect()

        def damage(obj, keys, item):
            for key in keys[:-1]:
                obj = obj[key]
            obj[keys[-1]] = item

        changes = [
            (("failure",), "partial"),
            (("groups", 1, "requests", 0, "cached_tokens"), 1),
            (("sample_sha256",), digest("different")),
            (("contract_sha256",), digest("other")),
            (("started_ns",), raw["groups"][0]["start_ns"]),
            (("released_ns",), raw["groups"][-1]["start_ns"]),
            (("groups",), raw["groups"][::-1]),
            (("groups", 1, "start_ns"), raw["groups"][0]["start_ns"]),
            (("groups", 0, "requests", 0, "input_ids_sha256"), digest("other")),
            (("groups", 0, "requests", 0, "visible_ns"), [1, 2]),
            (("groups", 0, "requests", 0, "finish"), "length"),
            (("groups", 2, "execution", "ranks", 0, "steps", 1, "slots", 0, 3), 0),
            (("groups", 0, "execution", "group_index"), 1),
            (("groups", 3, "execution", "activation_sha256"), digest("foreign")),
            (("token_ids", 2, 3, 1), 3),
            (("active_ranks", 1, "patch_sha256"), None),
            (("active_ranks", 0, "state_sha256"), raw["start"]["ranks"][0]["before_sha256"]),
            (("end", "ranks", 1, "after_sha256"), digest("not restored")),
            (("end", "ranks", 0, "released"), False),
        ]
        for keys, item in changes:
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                altered = deepcopy(raw)
                damage(altered, keys, item)
                calibration.verify(self.c, altered, self.sample)

    def test_failure_releases_on_partial_launch_stream_rank_and_rollback(self):
        for fault in (
            "launch",
            "partial",
            "step",
            "reader",
            "late",
            "stale",
            "release",
            "dirty",
            "undo",
        ):
            with self.subTest(fault=fault):
                self.setup_arm("new_optimized", fault, pin=fx.PATCH)
                with self.assertRaises((ValueError, RuntimeError)):
                    self.collect()
                self.assertTrue(self.owner.closed)
                self.assertTrue(all("release" in member.log for member in self.owner.members))

    def test_guard_interrupts_live_batch_before_second_width(self):
        self.setup_arm()

        def guard():
            self.checks += 1
            if self.checks == 4:
                raise TimeoutError("guard")

        with self.assertRaisesRegex(TimeoutError, "guard"):
            self.collect(guard)
        self.assertTrue(self.owner.closed)
        self.assertTrue(self.owner.aborts)
        self.assertEqual(len(self.logs), 1)

    def test_prep_rejects_drift_before_launch(self):
        for fault in ("prompt", "width", "duplicate", "sample", "length"):
            with self.subTest(fault=fault):
                self.setup_arm()
                if fault == "prompt":
                    self.prompts[1][0] = "changed"
                elif fault == "width":
                    self.c["slots"][3].pop()
                elif fault == "duplicate":
                    self.c["slots"][1][1] = self.c["slots"][0][0]
                elif fault == "length":
                    self.c["output_limits"][0] = 1
                else:
                    self.sample = "0" * 64
                with self.assertRaises(ValueError):
                    self.collect()
                self.assertFalse(self.calls)

    def test_unexpected_patch_or_stop_ids_and_changed_tokenizer_rejected(self):
        for fault in ("patch", "stop", "encoding"):
            with self.subTest(fault=fault):
                self.setup_arm("new_optimized")
                if fault == "patch":
                    self.c["patch_sha256"] = fx.PATCH
                elif fault == "stop":
                    self.c["stop_ids"] = [5]
                else:
                    self.c["slots"][0][0]["input_ids_sha256"] = digest("different")
                with self.assertRaises(ValueError):
                    self.collect()
                if fault == "patch":
                    self.assertFalse(self.owner.launched or self.logs)
                else:
                    self.assertTrue(self.owner.closed)
