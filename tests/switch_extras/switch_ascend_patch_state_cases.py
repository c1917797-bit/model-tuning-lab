"""Short-probe accounting with a real tiny checkpoint and explicitly CPU-only records."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from switch_ascend_trace_host_cases import _pair, _fixture, inv
from switch_patch_activation_cases import observation, snapshots

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_patch_state as job
    import switch_patch_evidence as evidence
    import switch_ascend_calibration as calibration
    import switch_cycle_engine as cycle
    from switch_trial import digest


class ShortProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = patch.object(sys, "path", [SCRIPTS, *sys.path])
        paths.start()
        cls.addClassCleanup(paths.stop)
        private = tempfile.TemporaryDirectory()
        cls.addClassCleanup(private.cleanup)
        cls.root = Path(private.name)
        cls.target = cls.root / "new"
        case = _pair(cls.root)["case"]
        case["model"]["framework"] = "vllm=0.30.0|vllm_ascend=0.30.0|cann=9.2.1"
        _fixture(cls.root / "image", "0.30.0")
        image = inv.inspect_image(cls.root / "image")
        registry = cls.root / "registered.json"
        registry.write_text(json.dumps({"0.30.0": image}))
        swap = patch.object(job.host.launch, "REGISTRY", registry)
        swap.start()
        cls.addClassCleanup(swap.stop)
        cfg = dict(case["baseline"], mtp=0, graph=0, prefix_cache=0, prefill_chunk=16)
        cls.opts = dict(
            case=case,
            config=cfg,
            chunked_prefill=True,
            prompt_ids=[1, 2],
            physical="6,7",
            visible="0,1",
            resources=[6, 7],
            hardware_sha256=digest("test machine"),
            patch_sha256=digest("test patch"),
            image=image,
            archive_sha256=sha256(job.host.delivery.build()).hexdigest(),
        )
        with patch.object(job.host.launch, "Engine") as blocked:
            cls.contract = job.prepare(cls.target, **cls.opts)
            blocked.assert_not_called()

    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.shared = Path(private.name)
        self.grant = dict(
            schema="switch-ascend-grant/v1",
            scope="cpu_test",
            resources=[6, 7],
            allocation_sha256=digest("CPU unit test"),
            limit_ns=60 * 10**9,
            hardware_sha256=self.contract["hardware_sha256"],
            review_sha256=digest(self.contract),
            expires_unix_ns=time.time_ns() + 60 * 10**9,
        )
        self.meter = job.Meter(self.shared, grant=self.grant, grant_sha256=digest(self.grant))
        self.arms = []
        self.closed = []

    def collect(self, *, fault=None):
        def observe(raw, c, engine, patch):
            i = len(self.arms)
            self.arms.append(raw["operation"]["permit"]["arm"])
            raw["observation"] = obs = observation(c["ticket"], i)
            if fault == "logits" and i == 1:
                obs["steps"][-1]["logits"]["sha256"] = digest("different")
                for rank in obs["ranks"]:
                    rank["steps_sha256"] = digest(obs["steps"])
            seed = 2 if i == 2 and fault == "reuse" else i + 1
            snapshots(c, raw, seed=seed, model_path=str(self.target))

        def launch():
            def close():
                self.closed.append(True)
                return fault != "close"

            return SimpleNamespace(close=close)

        with patch.object(job, "_observe", observe):
            return job._collect(
                self.meter,
                self.contract,
                lambda op: None if fault == "deny" else digest(op),
                launch,
                self.fail,
            )

    def test_six_fresh_charges_with_originals_and_no_production_promotion(self):
        proof, pin = self.collect()
        self.assertEqual(self.arms, list(job.ARMS) * 2)
        self.assertEqual(self.closed, [True] * 6)
        result = evidence.validate(proof, pin, scope="cpu_test")
        self.assertEqual(result["head_sha256"], self.meter.head)
        self.assertGreater(result["settled_card_ns"], 0)
        audit = self.shared / ("patch-state-" + self.grant["allocation_sha256"])
        evidence._original(audit, 6, pin)
        with self.assertRaises(ValueError):
            evidence.validate(proof, pin)
        with self.assertRaises(ValueError):
            self.collect()
        row = audit / "00000000.json"
        row.write_text("{}")
        with self.assertRaises((KeyError, ValueError)):
            evidence._original(audit, 0, digest(proof["raws"][0]))

    def test_changed_proof_even_if_outer_pin_is_recomputed(self):
        proof, _ = self.collect()
        for change in (
            lambda p: p["raws"][1]["operation"]["permit"].update(arm="disabled"),
            lambda p: p["raws"][1]["active"][0].update(patch_sha256=None),
            lambda p: p["closed"][-1]["lease"].update(release_sha256=digest("foreign")),
            lambda p: p["settlement"].update(settled_card_ns=0),
            lambda p: p["raws"].pop(),
            lambda p: p["contract"]["settings"].update(mtp=1),
            lambda p: p["raws"].reverse(),
        ):
            doc = deepcopy(proof)
            change(doc)
            with self.assertRaises(ValueError):
                evidence.validate(doc, digest(doc), scope="cpu_test")

    def test_first_difference_stops_before_third_launch_and_preserves_charges(self):
        with self.assertRaisesRegex(ValueError, "enabled.*logits"):
            self.collect(fault="logits")
        self.assertEqual(self.arms, ["disabled", "enabled"])
        self.assertEqual(self.meter.assert_released()["settlements"], 2)
        self.assertEqual(len(self.closed), 2)

    def test_restart_cannot_relabel_the_same_worker_group(self):
        with self.assertRaisesRegex(ValueError, "fresh patch process group"):
            self.collect(fault="reuse")
        self.assertEqual(self.arms, list(job.ARMS))
        self.assertEqual(self.meter.assert_released()["settlements"], 3)

    def test_denial_never_opens_first_lease(self):
        with self.assertRaisesRegex(ValueError, "denied"):
            self.collect(fault="deny")
        self.assertFalse(self.arms)
        self.assertEqual(self.meter.assert_released()["settlements"], 0)

    def test_unknown_release_quarantines_allocation(self):
        with self.assertRaisesRegex(ValueError, "not released"):
            self.collect(fault="close")
        self.assertTrue(self.meter.report()["pending"])
        self.assertEqual(self.meter.index, 1)
        self.assertFalse(self.meter.state["closed"])

    def test_wrong_config_or_prompt_rejected_before_launch(self):
        for change in (
            dict(mtp=1),
            dict(graph=1),
            dict(prefix_cache=1),
            dict(dp=2),
            dict(prefill_chunk=1),
        ):
            with self.assertRaises(ValueError):
                job.prepare(
                    self.target, **dict(self.opts, config=dict(self.opts["config"], **change))
                )
        for change in (dict(prompt_ids=[2, 1]), dict(resources=[7, 6]), dict(patch_sha256=None)):
            with self.assertRaises(ValueError):
                job.prepare(self.target, **dict(self.opts, **change))

    def test_missing_patch_state_fails_before_calibration_lease(self):
        c = dict(patch_sha256=digest("compute"), capacity=dict(feasible=True))
        meter = SimpleNamespace(
            state={"closed": []},
            grant={"scope": "ascend"},
            head=None,
            pin=digest("approval"),
            begin=self.fail,
        )
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            calibration._sample(
                meter,
                None,
                c,
                None,
                self.fail,
                approval_sha256=digest(calibration._operation(c, meter.pin)),
            )

    def test_prepaid_patch_is_charged_once_and_overlap_is_refused(self):
        proof, pin = self.collect()
        end = proof["closed"][-1]["lease"]["end_ns"]
        grant = dict(self.grant, allocation_sha256=digest("calibration"))
        row = dict(
            grant=grant,
            settlement=dict(allocation_sha256=grant["allocation_sha256"], settled_card_ns=8),
            lease=dict(
                start_ns=end,
                end_ns=end + 4,
                clock_sha256=self.meter.clock_sha256,
                lease_sha256=digest("lease"),
            ),
            approval_sha256=digest("approval"),
            patch_state=(proof, pin),
        )
        self.assertEqual(
            calibration.check_allocations([row]), 8 + proof["settlement"]["settled_card_ns"]
        )
        row["lease"]["start_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "overlapping"):
            calibration.check_allocations([row])


class PriceBook(unittest.TestCase):
    def test_all_candidates_need_separate_evidence_even_before_screening(self):
        native = digest("control")
        review = dict(review_sha256=digest("review"))
        entries = []
        rows = {}
        for i in (0, 1):
            cfg = dict(prefill_chunk=32 + i)
            key = digest(cfg)
            rows[key] = dict(config_sha256=key, patch_state_sha256=digest(["trace", i]))
            entries.append(
                dict(
                    plan=dict(
                        arms=dict(
                            new_native=dict(runtime_sha256=native),
                            new_optimized=dict(runtime_sha256=key),
                        ),
                        preflight=dict(profiles=dict(configs=dict(new_optimized=cfg))),
                    )
                )
            )
        binding = dict(
            schema="switch-cycle-patch/v2",
            **review,
            native_runtime_sha256=native,
            patch_sha256=digest("code"),
            candidates=rows,
        )
        delivery = binding, digest(binding)
        with self.assertRaisesRegex(ValueError, "verifier"):
            cycle._patch_book(self, delivery, review, entries)
        with self.assertRaisesRegex(ValueError, "entire"):
            cycle._patch_book(self, delivery, review, entries[:1])

        def verify(plan, pin):
            key = plan["arms"]["new_optimized"]["runtime_sha256"]
            return dict(runtime_sha256=key, patch_state_sha256=rows[key]["patch_state_sha256"])

        runtime = SimpleNamespace(admit_patch=verify)
        result = cycle._patch_book(runtime, delivery, review, entries)
        self.assertIn("patch_states_sha256", result)
        self.assertEqual(cycle._patch_book(self, None, review, entries), {})
        runtime.admit_patch = lambda plan, pin: verify(entries[0]["plan"], pin)
        with self.assertRaisesRegex(ValueError, "approval"):
            cycle._patch_book(runtime, delivery, review, entries)
        with self.assertRaisesRegex(ValueError, "approval"):
            cycle._gate(runtime, delivery, review, entries[1]["plan"])
