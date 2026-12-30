"""Tiny byte models, in-memory workers and real CPU-test lease settlement only."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from switch_ascend_calibration_capture_cases import Session
from switch_ascend_engine_cases import _fixture, inv
from switch_rewrite_preflight_cases import prepare_test

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_calibration as calibration
    import switch_ascend_cohort as cohort
    from switch_trial import digest


class ByteSession(Session):
    """The existing memory-only rank fixture with the frozen tokenizer and stop ID."""

    def __init__(self, c, sid, tokenizer, fault):
        super().__init__(c["name"], sid, fault, c["config"]["mtp"])
        self.cfg = deepcopy(c["config"])
        self.arm = deepcopy(c["arm"])
        self.stop_ids = c["stop_ids"]
        self.encode = tokenizer.encode

    def step(self):
        items = super().step()
        for item in items:
            if item.finished:
                item.outputs[0].token_ids[-1] = self.stop_ids[0]
        return items


class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.object(sys, "path", [SCRIPTS, *sys.path])
        env.start()
        cls.addClassCleanup(env.stop)
        private = tempfile.TemporaryDirectory()
        cls.addClassCleanup(private.cleanup)
        cls.root = Path(private.name)
        _, profiles = prepare_test(cls.root)
        # Different reversible vocabularies force a real per-model input check.
        path = cls.root / "old" / "tokenizer.json"
        tok = json.loads(path.read_bytes())
        vocab = tok["model"]["vocab"]
        vocab["x"], vocab["y"] = vocab["y"], vocab["x"]
        path.write_text(json.dumps(tok), encoding="utf-8")
        cls.encoders = {}
        checkpoints = {}
        for side, role in (("source", "old"), ("target", "new")):
            root = cls.root / role
            (root / "generation_config.json").write_text('{"eos_token_id":257}')
            profile = profiles[role]
            profile.pop("synthetic")
            profile["model"]["framework"] = "vllm=0.30.0|vllm_ascend=0.30.0|cann=9.2.1"
            profile["hardware"].update(devices=2, tp_group_size=2)
            profile["baseline"].update(tp=2, batch=16, max_num_seqs=16)
            info = calibration.refs.checkpoint.inventory(root)
            checkpoints[side] = calibration.refs.checkpoint.pin(
                info, profile["model"]["name"], "test"
            )
            cls.encoders[role] = calibration.refs.source._encoder(root, profile, None)[0]
        case = profiles["new"]
        case.update(
            checkpoints=checkpoints,
            workloads=[
                dict(input_tokens=3, output_tokens=8, weight=1, batch=b) for b in calibration.WIDTHS
            ],
        )
        cls.bundle = cohort.build(cls.root / "new", [f"x{i:02d}" for i in range(30)], case=case)
        release = "0.30.0"
        _fixture(cls.root / "image", release)
        image = inv.inspect_image(cls.root / "image")
        registry = cls.root / "registry.json"
        registry.write_text(json.dumps({release: image}))
        swap = patch.object(calibration.host.launch, "REGISTRY", registry)
        swap.start()
        cls.addClassCleanup(swap.stop)
        cls.options = dict(
            old=profiles["old"],
            image=image,
            archive_sha256=sha256(calibration.host.delivery.build()).hexdigest(),
            hardware_sha256=digest("private CPU-test hardware"),
            expected_cohort_sha256=digest(cls.bundle),
        )
        cls.config = dict(case["baseline"], mtp=1)

    def prepare(self, name="new_native", *, bundle=None, root=None, **changes):
        path = self.root / ("old" if name == "old_best" else "new")
        return calibration.prepare(
            root or path, bundle or self.bundle, name=name, **dict(self.options, **changes)
        )

    def test_prepare_all_arms_reencodes_old_slots_and_preserves_cohort(self):
        pin = digest(self.bundle)
        with patch.object(calibration.host.launch, "Engine") as blocked:
            native = self.prepare()
            old = self.prepare("old_best")
            candidate = self.prepare(
                "new_optimized", config=self.config, patch_sha256=digest("patch")
            )
        blocked.assert_not_called()
        self.assertEqual(digest(self.bundle), pin)
        self.assertEqual(native["slots"], candidate["slots"])
        self.assertNotEqual(native["arm"]["runtime_sha256"], candidate["arm"]["runtime_sha256"])
        self.assertNotEqual(native["arm"]["tokenizer_sha256"], old["arm"]["tokenizer_sha256"])
        for contract, role in ((native, "new"), (old, "old"), (candidate, "new")):
            self.assertEqual(contract["purpose"], "quote_calibration")
            self.assertEqual([len(g) for g in contract["slots"]], [1, 5, 8, 16])
            for group, prompts in zip(contract["slots"], self.bundle["prompts"]):
                for slot, text in zip(group, prompts):
                    ids = self.encoders[role].encode(text, add_special_tokens=False).ids
                    self.assertEqual(slot["input_ids_sha256"], digest(ids))
                    self.assertEqual(slot["input_tokens"], len(ids))
        self.assertNotEqual(
            native["slots"][0][0]["input_ids_sha256"], old["slots"][0][0]["input_ids_sha256"]
        )

    def test_unapproved_or_unchanged_treatment_and_hardware_mismatch(self):
        wrong_machine = deepcopy(self.options["old"])
        wrong_machine["hardware"]["devices"] = 4
        different_version = deepcopy(self.options["old"])
        different_version["model"]["revision"] = "other"
        for name, options in (
            ("new_native", dict(config=self.config)),
            ("new_native", dict(old=wrong_machine)),
            ("old_best", dict(old=different_version)),
            ("new_native", dict(archive_sha256=digest("wrong archive"))),
            ("old_best", dict(patch_sha256=digest("no"))),
            ("new_optimized", {}),
            ("new_optimized", dict(config=self.bundle["case"]["baseline"])),
            ("new_optimized", dict(config=dict(self.config, tp=1))),
            ("new_optimized", dict(config=dict(self.config, prefix_cache=1))),
            ("new_optimized", dict(config=dict(self.config, max_model_len=11))),
            ("new_native", dict(expected_cohort_sha256=digest("other"))),
            ("old_best", dict(root=self.root / "new")),
        ):
            with self.subTest(name=name, options=options), self.assertRaises(ValueError):
                self.prepare(name, **options)

    def test_capacity_checks_slots_prefill_and_draft_work_on_each_replica(self):
        for update in (
            dict(max_num_seqs=15),
            dict(batch=15),
            dict(max_num_batched_tokens=47),
            dict(max_num_batched_tokens=31, prefill_chunk=1),
            dict(max_num_batched_tokens=47, prefill_chunk=1, chunked_prefill=False),
            dict(tp=1, dp=2, max_num_seqs=7),
        ):
            with (
                self.subTest(update=update),
                self.assertRaisesRegex(ValueError, "calibration capacity"),
            ):
                self.prepare("new_optimized", config=dict(self.config, **update))
        exact = dict(self.config, tp=1, dp=2, max_num_seqs=8, batch=8, max_num_batched_tokens=24)
        self.assertEqual(self.prepare("new_optimized", config=exact)["config"], exact)

    def test_reordered_width_and_forged_target_encoding_block_before_start(self):
        changed = deepcopy(self.bundle)
        for group in (changed["slots"], changed["prompts"], changed["case"]["workloads"]):
            group.reverse()
        changed["case_sha256"] = digest(changed["case"])
        with self.assertRaisesRegex(ValueError, "four independent"):
            self.prepare(bundle=changed, expected_cohort_sha256=digest(changed))
        changed = deepcopy(self.bundle)
        slot = changed["slots"][2][3]
        slot["input_ids_sha256"] = digest([11, 12, 13])
        changed["input_pins"][slot["prompt_sha256"]] = slot["input_ids_sha256"]
        with self.assertRaisesRegex(ValueError, "changed or oversized"):
            self.prepare(bundle=changed, expected_cohort_sha256=digest(changed))

    def allocation(self, c):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        shared = Path(private.name) / "meter"
        self.folder = Path(private.name) / "private"
        for path in (shared, self.folder):
            path.mkdir(mode=0o700)
        grant = dict(
            schema="switch-ascend-grant/v1",
            scope="cpu_test",
            allocation_sha256=digest("local"),
            hardware_sha256=c["arm"]["hardware_sha256"],
            review_sha256=digest(c),
            resources=[3, 4],
            limit_ns=20 * 10**9,
            expires_unix_ns=time.time_ns() + 60 * 10**9,
        )
        self.meter = calibration.Meter(shared, grant=grant, grant_sha256=digest(grant))
        self.sessions = []

    def sample(self, c, fault=None):
        def factory(name, sid):
            session = ByteSession(c, sid, self.encoders[calibration.prep.ROLES[name]], fault)
            self.sessions.append(session)
            return session

        return calibration._sample(
            self.meter,
            self.folder,
            c,
            self.bundle["prompts"],
            calibration.runtime.make_factory(factory, patch_sha256=c["patch_sha256"]),
            approval_sha256=digest(calibration._operation(c, self.meter.pin)),
        )

    def test_real_cpu_settlement_four_width_arithmetic_and_no_production_rates(self):
        for name, options in (
            ("old_best", {}),
            ("new_native", {}),
            ("new_optimized", dict(config=self.config, patch_sha256=digest("patch"))),
        ):
            with self.subTest(name=name):
                contract = self.prepare(name, **options)
                self.allocation(contract)
                result, pin = self.sample(contract)
                self.assertEqual(pin, digest(result))
                self.assertTrue(self.sessions[0].closed)
                bill = result["settlement"]
                raw, lease = result["original"], result["lease"]
                self.assertEqual(bill["scope"], "cpu_test")
                self.assertFalse(bill["pending"])
                self.assertEqual(
                    bill["by_purpose_card_ns"],
                    {"quote_calibration": 2 * (lease["end_ns"] - lease["start_ns"])},
                )
                self.assertTrue(
                    lease["start_ns"] <= raw["started_ns"] < raw["released_ns"] <= lease["end_ns"]
                )
                for i, record in enumerate((raw, result)):
                    stored = json.loads((self.folder / f"{i:08d}.json").read_bytes())
                    self.assertEqual(stored.pop("sha256"), digest(stored))
                    self.assertEqual(stored, record)
                with self.assertRaises(ValueError):
                    self.sample(contract)
                self.assertEqual(len(self.sessions), 1)
                rates = calibration._rates(raw, lease, contract)
                self.assertEqual([r["batch"] for r in rates], list(calibration.WIDTHS))
                last = max(r["end_ns"] for r in raw["groups"][-1]["requests"])
                previous = raw["groups"][0]["start_ns"]
                for row, group in zip(rates, raw["groups"]):
                    phases = calibration.capture.timing.analyze(group)["phases"]
                    for key, phase, num in (
                        ("prefill_tps", "prefill", 3),
                        ("decode_tps", "decode", 1 + contract["config"]["mtp"]),
                    ):
                        self.assertEqual(
                            row[key],
                            num * row["batch"] * 10**9 // phases[phase]["exposure_upper_ns"],
                        )
                    self.assertEqual(row["draft_tps"] > 0, bool(contract["config"]["mtp"]))
                    self.assertEqual(
                        row["startup_ns"], raw["groups"][0]["start_ns"] - lease["start_ns"]
                    )
                    self.assertEqual(row["release_ns"], lease["end_ns"] - last)
                    self.assertGreaterEqual(row["group_ns"], group["start_ns"] - previous)
                    previous = max(r["end_ns"] for r in group["requests"])
                with self.assertRaisesRegex(ValueError, "outside lease"):
                    calibration._rates(raw, dict(lease, end_ns=raw["released_ns"] - 1), contract)
                with self.assertRaisesRegex(ValueError, "Ascend calibration"):
                    calibration.rates(
                        result, expected_sha256=pin, expected_contract_sha256=digest(contract)
                    )

    def test_rejected_before_launch_and_failed_rank_quarantined_without_price(self):
        c = self.prepare()
        self.allocation(c)
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            self.sample(dict(c, timeout_s=2))
        self.assertFalse(self.sessions or self.meter.report()["pending"])
        with self.assertRaisesRegex(RuntimeError, "missing rank"):
            self.sample(c, "reader")
        self.assertTrue(self.sessions[0].closed)
        self.assertTrue(self.meter.report()["pending"])
        self.assertIn("quarantined", self.meter.state)
        self.assertEqual(
            json.loads((self.folder / "failure.json").read_bytes()),
            dict(error="RuntimeError", contract_sha256=digest(c)),
        )
        self.assertFalse((self.folder / "00000001.json").exists())
        with self.assertRaisesRegex(ValueError, "previously used"):
            self.sample(c)
        self.assertEqual(len(self.sessions), 1)

    def test_patch_rollback_fault_has_no_settled_receipt(self):
        c = self.prepare("new_optimized", config=self.config, patch_sha256=digest("patch"))
        self.allocation(c)
        with self.assertRaisesRegex(RuntimeError, "rollback failed"):
            self.sample(c, "undo")
        self.assertTrue(self.sessions[0].closed)
        self.assertTrue(all("release" in w.log for w in self.sessions[0].members))
        self.assertTrue(self.meter.report()["pending"])
        self.assertFalse(self.meter.state["closed"])
        self.assertFalse((self.folder / "00000000.json").exists())
