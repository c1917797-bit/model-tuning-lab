"""Source-only DP handoff, calibrated quotes and independent CPU replica replay."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import switch_ascend_control_bundle_cases as fx
import switch_ascend_control_cases as comparison
import switch_ascend_replica_probe_cases as workers

inc = fx.control.incumbent
cal = fx.control.calibration
digest = fx.digest


def _comparison(winner):
    """Isolate source verdicts. No CPU activity counts as an Ascend settlement."""

    def row(batch):
        fast = winner == inc.TREATMENT
        return dict(
            batch=batch,
            same_tokenizer=True,
            reasons=[],
            arms={
                name: dict(
                    runs=[dict(requests=320, measured_ns=100 if name == winner else 101)] * 3,
                    median=dict.fromkeys(inc.history.metrics._METRICS, 1),
                )
                for name in (inc.NATIVE, inc.TREATMENT)
            },
            pooled={
                k: dict(throughput_margin=0.01 if fast else -0.01)
                for k in inc.history.metrics._RATES
            },
            pooled_latency={k: dict(latency_margin=0) for k in inc.history.metrics._LATENCIES},
        )

    return patch.object(
        comparison.runner, "replay", return_value=([row(w) for w in cal.WIDTHS], {})
    )


class Handoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(fx.Bundle):
            _class_cleanups = []

        cls.addClassCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()
        cls.f = f = Fixture()
        f.setUp()
        cls.addClassCleanup(f.doCleanups)
        cls.reviewed = fx.bundle.prepare(
            **f.inputs, **f.approved, hardware_sha256=f.hardware, coordinated_dp=True
        )
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.file = Path(tmp.name) / "comparison.json"
        cls.file.write_bytes(json.dumps(dict(plan=cls.reviewed["plan"], evidence={})).encode())
        cls.pin = sha256(cls.file.read_bytes()).hexdigest()

    def setUp(self):
        self.case = deepcopy(self.f.draft["case"])
        self.old = deepcopy(self.f.draft["old"])
        self.args = dict(
            image=self.reviewed["image"],
            archive_sha256=self.reviewed["archive_sha256"],
            hardware_sha256=self.f.hardware,
        )
        self.proof = dict(old_original=self.file, old_best_evidence_sha256=self.pin)
        self.cohort = fx._cohort(None, None, case=self.case)

    def choose(self):
        return inc.select(
            self.file, expected_sha256=self.pin, old=self.old, case=self.case, **self.args
        )["old"]

    def contract(self, old, name="old_best", **kwargs):
        config = self.reviewed["choices"]["target"]["selected"] if name == "new_optimized" else None
        return cal.prepare(
            self.f.pair.roots["source" if name == "old_best" else "target"],
            self.cohort,
            name=name,
            old=old,
            config=config,
            expected_cohort_sha256=digest(self.cohort),
            **self.args,
            **kwargs,
        )

    def test_only_the_winning_source_can_switch_the_old_best_frontend(self):
        original = deepcopy(self.old)
        with self.assertRaises((ValueError, KeyError)):
            self.choose()
        with _comparison(inc.NATIVE):
            native = self.choose()
            self.assertNotIn("coordinated_dp", native)
            self.assertFalse(self.contract(native)["coordinated_dp"])
            with self.assertRaises(ValueError):
                self.contract(native, coordinated_dp=True, **self.proof)
        with _comparison(inc.TREATMENT):
            old = self.choose()
            self.assertIs(old.get("coordinated_dp"), True)
            self.assertEqual(self.old, original)
            self.assertEqual(old["baseline"], self.reviewed["choices"]["source"]["selected"])
            c = self.contract(old, coordinated_dp=True, **self.proof)
            self.assertIs(c["coordinated_dp"], True)
            self.assertEqual(c["old_best_evidence_sha256"], self.pin)
            self.assertEqual(c["arm"]["devices"], 4)
            self.assertEqual(
                c["arm"]["runtime_sha256"],
                self.reviewed["plan"]["arms"][inc.NATIVE]["runtime_sha256"],
            )
            self.assertIsNone(c["patch_sha256"])
            for kw in (
                {},
                self.proof,
                dict(coordinated_dp=True),
                dict(self.proof, coordinated_dp=True, old_best_evidence_sha256=digest("swapped")),
            ):
                with self.subTest(kw=kw), self.assertRaises(ValueError):
                    self.contract(old, **kw)
            for name in (inc.NATIVE, inc.TREATMENT):
                with self.assertRaises(ValueError):
                    self.contract(old, name, coordinated_dp=True, **self.proof)
            for tag in (None, 1, False, "true"):
                drift = dict(old, coordinated_dp=tag)
                if tag is None:
                    del drift["coordinated_dp"]
                with self.subTest(tag=tag), self.assertRaises(ValueError):
                    inc.verify_incumbent(
                        self.file, expected_sha256=self.pin, old=drift, case=self.case, **self.args
                    )
        with _comparison(inc.NATIVE), self.assertRaises(ValueError):
            self.contract(old, coordinated_dp=True, **self.proof)

    def test_repinning_a_winner_does_not_override_layout_locks_or_source_proof(self):
        with _comparison(inc.TREATMENT):
            old = self.choose()
            old["limits"]["allow_dp"] = False
            with self.assertRaisesRegex(ValueError, "fixed_dp"):
                self.contract(old, coordinated_dp=True, **self.proof)
        plan = deepcopy(self.reviewed["plan"])
        prior = plan["preflight"]["profiles"]["new"]
        prior.pop("coordinated_dp")
        with self.assertRaisesRegex(ValueError, "replica mode"):
            inc._bind(plan, self.case, self.old, **self.args)
        prior["coordinated_dp"] = True
        prior.pop("control_study")
        with self.assertRaisesRegex(ValueError, "independent"):
            inc._bind(plan, self.case, self.old, **self.args)

    def test_reprice_only_the_calibrated_source_keep_allocation_and_proof_separate(self):
        with _comparison(inc.TREATMENT):
            old = self.choose()
            contracts = [
                self.contract(old, coordinated_dp=True, **self.proof),
                self.contract(old, inc.NATIVE),
                self.contract(old, inc.TREATMENT),
            ]
            # Only quote assembly is under test here. Price doubles never enter
            # the real device validator. The CPU scope must be rejected there.
            results = [
                dict(
                    contract=c,
                    original={},
                    grant=dict(resources=[0, 1, 2, 3], hardware_sha256=self.f.hardware),
                    lease=dict(
                        start_ns=i * 2 + 1,
                        end_ns=i * 2 + 2,
                        lease_sha256=digest(["test", i]),
                        clock_sha256=digest("boot"),
                    ),
                    settlement=dict(
                        allocation_sha256=digest(["allocation", i]),
                        settled_card_ns=4,
                        scope="cpu_test",
                    ),
                    approval_sha256=digest(["approval", i]),
                )
                for i, c in enumerate(contracts)
            ]
            catalog = self.f.draft["catalog"]

            def submit():
                selection = dict(
                    schema="switch-ascend-calibration-selection/v1",
                    reviewer_sha256=digest("fixture review"),
                    old_best_evidence_sha256=self.pin,
                    cohort_sha256=digest(self.cohort),
                    remaining_card_ns=10**14,
                    reprofile_s=2,
                    captures=[
                        dict(contract_sha256=digest(r["contract"]), result_sha256=digest(r))
                        for r in results
                    ],
                )
                return cal.draft(
                    results,
                    selection=selection,
                    selection_sha256=digest(selection),
                    case=self.case,
                    old=old,
                    catalog=catalog,
                    old_original=self.file,
                    **self.args,
                )

            with self.assertRaisesRegex(ValueError, "Ascend calibration"):
                submit()
            prices = fx.inventory._rates(4)
            with patch.object(cal, "rates", return_value=prices):
                doc = submit()
                self.assertEqual(doc["review"]["old"], old)
                self.assertEqual(doc["review"]["old_best"]["evidence_sha256"], self.pin)
                self.assertEqual(doc["review"]["old_best"]["batches"], prices)
                self.assertFalse(doc["performance_measured"] or doc["device_requested"])
                for index, key, value in (
                    (0, "coordinated_dp", False),
                    (0, "old_best_evidence_sha256", digest("changed")),
                    (1, "coordinated_dp", True),
                    (2, "coordinated_dp", True),
                ):
                    with (
                        patch.dict(contracts[index], {key: value}),
                        self.assertRaisesRegex(ValueError, "lineage"),
                    ):
                        submit()
                with (
                    patch.dict(results[0]["grant"], resources=[0, 1]),
                    self.assertRaisesRegex(ValueError, "different resources"),
                ):
                    submit()
            quotes = dict(
                old_best=prices,
                new_native=prices,
                candidates=[dict(config=contracts[-1]["config"], batches=prices)],
            )
            args = dict(
                case=doc["case"], catalog=catalog, old=old, quotes=quotes, **self.args, **self.proof
            )
            self.assertEqual(cal.review.draft(**args), doc["review"])
            with self.assertRaisesRegex(ValueError, "missing source"):
                cal.review.draft(**dict(args, old_original=None))
            quotes["candidates"][0]["config"] = old["baseline"]
            with self.assertRaisesRegex(ValueError, "synchronous"):
                cal.review.draft(**args)


class Capture(unittest.TestCase):
    def test_historical_repricing_must_replay_the_old_replica_proofs(self):
        old = dict(model=dict(architecture="qwen3_5"), coordinated_dp=True)
        profiles = dict(new={}, old=old, configs={"old_best": dict(dp=2)})
        plan = dict(arms={}, preflight=dict(profiles=profiles))
        doc = dict(
            schema=inc.large.SCHEMA, receipts=[{}] * 4, profiles=profiles, arms={}, accounting={}
        )
        for replay in (inc._replay, cal.quote._replay):
            with (
                self.subTest(replay=replay),
                self.assertRaisesRegex(ValueError, "replica activations"),
            ):
                replay(plan, doc)

    def test_old_best_four_workers_no_patch_and_full_group_replay(self):
        test = workers.Joined()
        self.addCleanup(test.doCleanups)
        arm, raw = test.run_group(1, incumbent=True)
        self.assertTrue(all(r["patch_sha256"] is None for r in raw["active_ranks"]))
        for key in ("coordinated_dp", "old_best_evidence_sha256"):
            invalid = deepcopy(arm.c)
            invalid.pop(key)
            altered = dict(raw, contract_sha256=digest(invalid))
            with self.assertRaises(ValueError):
                cal.capture.verify(invalid, altered, arm.sample)
        invalid = deepcopy(raw)
        invalid["replicas"]["probes"].pop()
        with self.assertRaises(ValueError):
            cal.capture.verify(arm.c, invalid, arm.sample)
