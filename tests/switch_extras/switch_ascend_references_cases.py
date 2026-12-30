"""Private CPU fixtures use real local tokenizers, streaming and OS leases. No device API."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import switch_ascend_screen_cases as fx
from switch_ascend_engine_cases import _fixture, inv
from switch_rewrite_preflight_cases import prepare_test

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_cohort as cohort
    import switch_ascend_references as native
    from switch_trial import digest


class Engine(fx.Engine):
    closed = False
    release = True
    count = 0
    drift = False

    def __init__(self):
        super().__init__()
        for worker in self.members:
            worker.vllm_config.speculative_config = None

    def step(self):
        self.count += 1
        if self.drift and self.count > 4:
            self.bad = "answer"
        items = super().step()
        for item in items:
            item.outputs[0].index = 0
        return items

    def verify(self):
        return dict(pid=77)

    def close(self):
        self.closed = True
        return self.release


class References(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.object(sys, "path", [SCRIPTS, *sys.path])
        env.start()
        self.addCleanup(env.stop)
        for obj, name, fn in (
            (fx.probe, "clock_domain", lambda: fx.workers.CLOCK),
            (fx.rank, "clock_domain", lambda: fx.workers.CLOCK),
            (fx.rank, "identity", fx.workers.where),
        ):
            ctx = patch.object(obj, name, fn)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.engine = Engine()
        self.image = dict(worker_pins=fx.workers.pins())
        self.contract = dict(
            repetitions=2,
            devices=2,
            settings=dict(
                graph=0,
                kv_cache_gib=1,
                tp=2,
                dp=1,
                pp=1,
                max_num_seqs=2,
                max_num_batched_tokens=128,
                max_model_len=256,
                prefill_chunk=fx.workers.CFG["prefill_chunk"],
                prefix_cache=0,
                mtp=0,
            ),
            chunked_prefill=True,
            timeout_s=2,
            vocab_size=259,
            stop_ids=[2],
            output_limits=[5, 5],
        )
        prompts = [["abc", "def"], ["time"]]
        self.contract["slots"] = [
            [
                dict(
                    id=i,
                    prompt_sha256=sha256(p.encode()).hexdigest(),
                    input_ids_sha256=digest(list(p.encode())),
                )
                for i, p in enumerate(group)
            ]
            for group in prompts
        ]
        self.cohort = dict(prompts=prompts)
        shared = self.root / "shared"
        shared.mkdir(mode=0o700)
        self.grant = dict(
            schema="switch-ascend-grant/v1",
            allocation_sha256=digest("private"),
            hardware_sha256=digest("local"),
            review_sha256=digest(self.contract),
            resources=[3, 4],
            limit_ns=20 * 10**9,
            expires_unix_ns=time.time_ns() + 60 * 10**9,
            scope="cpu_test",
        )
        self.meter = native.Meter(shared, grant=self.grant, grant_sha256=digest(self.grant))

    def capture(self):
        return native._capture(
            self.meter, self.root, self.contract, self.cohort, self.image, lambda: self.engine
        )

    def test_rounds_reduced_to_screening_tokens_after_release(self):
        result = self.capture()
        self.assertTrue(self.engine.closed)
        self.assertEqual(self.engine.count, 8)
        self.assertEqual(result["references"][0][1]["answer_sha256"], digest([101, 2]))
        self.assertEqual(result["target_references"], list(map(digest, result["references"])))
        self.assertFalse(result["business_quality_established"] or result["deployment_permitted"])
        self.assertEqual(result["settlement"]["scope"], "cpu_test")
        with self.assertRaisesRegex(ValueError, "authorized Ascend"):
            native.bind({}, self.cohort, result, expected_sha256=digest(result))
        self.assertFalse(result["settlement"]["pending"])
        record = json.loads((self.root / "00000000.json").read_bytes())
        self.assertEqual(record.pop("sha256"), digest(record))
        self.assertEqual(record, result["original"])
        self.assertEqual(self.meter.state["closed"][0]["proof_sha256"], digest(record))
        with self.assertRaisesRegex(ValueError, "used reference"):
            self.capture()

    def test_denies_second_round_drift_but_charges_real_elapsed_time(self):
        self.engine.drift = True
        with self.assertRaisesRegex(ValueError, "nondeterministic"):
            self.capture()
        self.assertTrue(self.engine.closed)
        self.assertGreater(
            self.meter.assert_released()["by_purpose_card_ns"]["native_reference"], 0
        )
        record = json.loads((self.root / "00000000.json").read_bytes())
        self.assertEqual(record["failure"], "ValueError")
        self.assertEqual(len(record["rounds"]), 2)

    def test_runtime_tampering_empty_output_and_one_token_never_qualify(self):
        self.contract["slots"][0][0]["input_ids_sha256"] = digest([11, 12, 13])
        with self.assertRaisesRegex(ValueError, "live native"):
            self.capture()
        self.assertFalse(self.meter.assert_released()["pending"])
        bad = [[dict(token_ids=[2], finish="stop", input_ids_sha256=digest([11, 12, 13]))] * 2, []]
        with self.assertRaisesRegex(ValueError, "invalid native"):
            native._reduce(self.contract, [bad, bad])

    def test_expiry_during_marker_creation_quarantines_before_launch(self):
        with (
            patch.object(self.meter, "guard", side_effect=[None, ValueError("expired")]),
            self.assertRaisesRegex(ValueError, "expired"),
        ):
            self.capture()
        self.assertIn("quarantined", self.meter.state)
        self.assertTrue(self.meter.report()["pending"])
        self.assertFalse(self.engine.closed)
        self.assertEqual(self.engine.count, 0)

    def test_failed_release_quarantines_allocation(self):
        self.engine.release = False
        with self.assertRaisesRegex(ValueError, "not released"):
            self.capture()
        self.assertTrue(self.meter.report()["pending"])
        self.assertIn("quarantined", self.meter.state)
        self.assertFalse((self.root / "00000000.json").exists())

    def test_cpu_lease_cannot_use_production_entry(self):
        with (
            patch.object(native.host.launch, "Engine") as blocked,
            self.assertRaisesRegex(ValueError, "Linux"),
        ):
            native.run(
                self.root,
                self.cohort,
                self.root / "out",
                shared=self.root / "shared",
                grant=self.grant,
                grant_sha256=digest(self.grant),
                approve=digest,
                archive=b"",
                archive_sha256=digest("archive"),
                release="0.30.0",
            )
        blocked.assert_not_called()

    def test_real_checkpoint_and_cohort_review_does_not_need_preexisting_references(self):
        _, profiles = prepare_test(self.root)
        root = self.root / "new"
        (root / "generation_config.json").write_text('{"eos_token_id":257}')
        case = profiles["new"]
        del case["synthetic"]
        case["model"]["framework"] = "isolated-test"
        info = native.checkpoint.inventory(root)
        case["checkpoints"] = dict(
            target=native.checkpoint.pin(info, case["model"]["name"], "test")
        )
        case["workloads"] = [dict(input_tokens=3, output_tokens=4, batch=2, weight=1)]
        plan = cohort.build(root, ["abc", "def", "time"], case=case)
        release = "0.30.0"
        _fixture(self.root / "image", release)
        image = inv.inspect_image(self.root / "image")
        registry = self.root / "registry.json"
        registry.write_text(json.dumps({release: image}))
        archive = sha256(native.host.delivery.build()).hexdigest()
        opts = dict(image=image, hardware_sha256=digest("hardware"), archive_sha256=archive)
        with (
            patch.object(native.host.launch, "REGISTRY", registry),
            patch.object(native.host.launch, "Engine") as blocked,
        ):
            spec = native.prepare(root, plan, **opts)
            self.assertEqual(spec["target"], case["checkpoints"]["target"])
            self.assertEqual(spec["slots"], plan["slots"])
            self.assertEqual(spec["stop_ids"], [257])
            self.assertNotIn("target_references", plan)
            duplicate = deepcopy(plan)
            duplicate["slots"][0][1] = dict(duplicate["slots"][0][0], id=99)
            duplicate["prompts"][0][1] = duplicate["prompts"][0][0]
            with self.assertRaisesRegex(ValueError, "repeated"):
                native.prepare(root, duplicate, **opts)
            bad = deepcopy(plan)
            bad["case"]["baseline"]["chunked_prefill"] = True
            bad["case_sha256"] = digest(bad["case"])
            with self.assertRaisesRegex(ValueError, "top-level"):
                native.prepare(root, bad, **opts)
            changed = deepcopy(plan)
            changed["prompts"][0][0] = "xyz"
            with self.assertRaisesRegex(ValueError, "altered"):
                native.prepare(root, changed, **opts)
            wrong = deepcopy(plan)
            wrong["case"]["checkpoints"]["target"]["weights_sha256"] = digest(9)
            wrong["case_sha256"] = digest(wrong["case"])
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                native.prepare(root, wrong, **opts)
            blocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
