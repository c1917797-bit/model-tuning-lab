"""Disposable protocol fixtures. No service, network or device actions."""

from contextlib import contextmanager
from copy import deepcopy
import unittest
from unittest.mock import patch

import switch_arrivals_cases as arrivals
import switch_capture_cases as capture
import switch_joint_cases as joint
import switch_p0_cases as fixed
from switch_p0_cases import digest, p0, tune


class ServiceScope(unittest.TestCase):
    def fixture(self, cls):
        test = cls()
        self.addCleanup(test.doCleanups)
        test.setUp()
        return test

    def service(self, f):
        f.profile["synthetic"] = False
        f.policy.update(
            scope="service",
            runtime_sha256=digest("private contract runtime"),
            attestation_sha256=digest("independent test binding"),
        )
        return f.plan()["decision"]["request"]

    def test_external_pair_rejects_case_receipt_and_nested_offline_flags(self):
        f = self.fixture(fixed.Decisions)
        clean = f.record("chunk")
        score = p0.intake(f.case, clean, digest(clean))
        self.assertTrue(score["results"]["screening_pass"])
        self.assertFalse(score["results"]["deployment_permitted"])
        self.assertEqual(score["decision"], "inconclusive")
        for key, value in (
            ("synthetic", True),
            ("fixture", True),
            ("demo", True),
            ("offline", True),
            ("scope", "offline"),
            ("training_scope", "CPU-reference-v1"),
            ("mode", "demo"),
            ("source", "synthetic-inputs"),
            ("synthetic_trace", True),
            ("fixture", "false"),
        ):
            with self.subTest(key=key):
                marked = dict(f.case, **{key: value})
                with self.assertRaises(ValueError):
                    tune.plan(marked, [], root=f.root)
                for location in ("root", "batch", "request"):
                    rec = deepcopy(clean)
                    batch = rec["rounds"][0][0]
                    where = dict(root=rec, batch=batch, request=batch["requests"][0])
                    where[location][key] = value
                    with self.assertRaises(ValueError):
                        p0.intake(f.case, rec, digest(rec))
                    with self.assertRaises(ValueError):
                        tune.evaluate(f.case, "chunk", rec)

    def test_fixed_batch_cannot_hide_staggered_arrivals(self):
        f = self.fixture(fixed.Decisions)
        r = f.record("chunk")
        for pair in r["rounds"]:
            for b in pair:
                if b["arm"] == "chunk":
                    for j, row in enumerate(b["requests"]):
                        row.update(arrival_ms=j * 10, dispatch_ms=j * 10, cached_tokens=0)
        # 32 tokens on each arm. Ignoring arrival would report +66.7% in place of -96.7%.
        self.assertGreater(5 / 3 - 1, 0.66)
        self.assertLess(5 / (150 + 3) - 1, -0.96)
        with self.assertRaisesRegex(ValueError, "arrival"):
            p0.intake(f.case, r, digest(r))
        for key in ("arrival_ms", "dispatch_ms", "cached_tokens"):
            rec = f.record("chunk")
            rec["rounds"][0][0]["requests"][0][key] = 0
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "arrival"):
                tune.plan(f.case, [rec], root=f.root)

    def test_manual_attach_rechecks_nested_provenance(self):
        f = self.fixture(fixed.Decisions)
        rec = f.record("chunk")
        pair = p0.intake(f.case, rec, digest(rec))
        j = self.fixture(joint.Decisions)
        req = self.service(j)
        row = j.plan([j.simulate(req)])["observations"][0]
        proposal = joint.evidence.proposal(j.case, j.policy, j.profile, req, row)
        for item in (pair, proposal):
            args = item.pop("switch_memory")
            args.pop("schema")
            self.assertTrue(p0.switch_memory.attach(item, **args)["switch_memory"]["matched"])
            for key, value in (
                ("fixture", True),
                ("scope", "offline"),
                ("synthetic", True),
                ("evidence", "0" * 64),
            ):
                with patch.dict(item["results"], {key: value}), self.assertRaises(ValueError):
                    p0.switch_memory.attach(item, **args)

    def test_nonzero_references_and_disjoint_proofs(self):
        f = self.fixture(fixed.Decisions)
        empty = "0" * 64
        for key in ("answer_sha256", "prompt_sha256"):
            with self.subTest(key=key):
                with patch.dict(f.ref[0], {key: empty}):
                    case = dict(f.case, dataset_sha256=digest(f.ref))
                    rec = dict(f.record("chunk"), case_sha256=digest(case))
                    with self.assertRaises(ValueError):
                        p0.intake(case, rec, digest(rec))
                    with self.assertRaises(ValueError):
                        tune.evaluate(case, "chunk", rec)
        rec = f.record("chunk")
        with self.assertRaises(ValueError):
            p0.intake(f.case, rec, empty)
        for other in (0, 1):
            bad = deepcopy(rec)
            bad["rounds"][0][0]["proof_sha256"] = bad["rounds"][0][other]["sample_id"]
            with self.assertRaisesRegex(ValueError, "activation"):
                p0.intake(f.case, bad, digest(bad))
        f.case["limits"]["min_quality"] = 0.9
        rec = f.record("chunk")
        for pair in rec["rounds"]:
            for b in pair:
                b["requests"][0]["answer_sha256"] = empty
        failed = p0.intake(f.case, rec, digest(rec))
        self.assertFalse(failed["switch_memory"]["matched"])
        self.assertIn("quality", failed["results"]["hard_failures"])

    def test_cpu_callback_stays_offline_and_service_activation_cannot_drop_flags(self):
        f = self.fixture(capture.CaptureTest)
        f.case.update(scope="offline", fixture=True)
        with patch.object(capture.cap, "_batch") as batch:
            # Use an independently valid CPU receipt shape for this scope-only check.
            rows = [
                dict(**r, input_tokens=32, tokens=3, finish="stop", first_ms=1, last_ms=2, end_ms=3)
                for r in f.ref
            ]
            batch.return_value = rows
            rec = f.collect()
            self.assertFalse(tune.evaluate(f.case, "chunk", rec)["hard_failures"])
            with self.assertRaises(ValueError):
                p0.intake(f.case, rec, digest(rec))
            f.case.pop("fixture")
            f.case.pop("scope")
            f.case["target"].update(
                soc="Ascend910B4", framework="runtime", workload="queries", model="model"
            )
            original = f.activate
            for at_entry in (True, False):

                @contextmanager
                def flagged(*args):
                    with original(*args) as proof:
                        proof["fixture"] = at_entry
                        yield proof
                        proof["fixture"] = True

                batch.reset_mock()
                f.activate = flagged
                with self.assertRaises(ValueError):
                    f.collect()
                self.assertEqual(batch.call_count, int(not at_entry))

    def test_unbound_joint_defaults_and_offline_rows_do_not_enter_service(self):
        f = self.fixture(joint.Decisions)
        prev = f.plan()["decision"]["request"]
        replay = f.simulate(prev)
        replay["fixture"] = True
        row = f.plan([replay])["observations"][0]
        req = self.service(f)
        empty = joint.joint.defaults(f.case, f.profile)
        for key in ("runtime_sha256", "references"):
            with patch.dict(f.policy, {key: empty[key]}):
                with self.assertRaisesRegex(ValueError, "unbound"):
                    f.plan()
        for request in (prev, req):
            with self.assertRaises(ValueError):
                joint.evidence.proposal(f.case, f.policy, f.profile, request, row)
        stripped = {k: v for k, v in row.items() if k not in ("scope", "request_sha256")}
        with self.assertRaises(ValueError):
            joint.evidence.proposal(f.case, f.policy, f.profile, req, stripped)
        with self.assertRaises(ValueError):
            joint.evidence.verify(
                f.case, f.policy, prev, dict(replay, scope="service", fixture=False), set()
            )
        valid = f.simulate(req)
        trial = f.plan([valid])["observations"][0]
        for src in (f.case, f.policy, f.profile, req, trial, trial["cells"][0]):
            with patch.dict(src, demo=True), self.assertRaises(ValueError):
                joint.evidence.proposal(f.case, f.policy, f.profile, req, trial)
        for location in ("receipt", "cell", "arm", "request"):
            rec = deepcopy(valid)
            cell = rec["cells"][0]
            arm = cell["pairs"][0][0]
            where = dict(receipt=rec, cell=cell, arm=arm, request=arm["requests"][0])
            where[location]["synthetic"] = True
            with self.subTest(location=location), self.assertRaises(ValueError):
                joint.evidence.verify(f.case, f.policy, req, rec, set())
        valid["cells"][1]["pairs"][0][1]["requests"][1].update(
            arrival_ms=10, dispatch_ms=10, cached_tokens=0
        )
        with self.assertRaisesRegex(ValueError, "arrival"):
            f.plan([valid])

    def test_bound_mixed_traffic_keeps_wall_clock_and_rejects_flagged_proof(self):
        mixed = self.fixture(arrivals.MixedTraffic)
        f = mixed.configure()
        req = self.service(f)
        rec = mixed.collect(mixed.stream)
        result = joint.evidence.verify(f.case, f.policy, req, rec, set())
        self.assertFalse(result["hard_failures"])
        for j, pair in enumerate(rec["cells"][0]["pairs"][1:]):
            for batch in pair:
                requests = batch["requests"]
                wall = max(r["arrival_ms"] + r["end_ms"] for g in requests for r in g)
                arm = "control" if batch["arm"] == "control" else "treatment"
                row = result["wall"][arm][j]
                self.assertAlmostEqual(row["throughput_tps"], 10000 / wall)
        rec["cells"][0]["pairs"][0][0]["requests"][0][1]["scope"] = "demo"
        with self.assertRaises(ValueError):
            joint.evidence.verify(f.case, f.policy, req, rec, set())

        mixed = self.fixture(arrivals.MixedTraffic)
        f = mixed.configure()
        self.service(f)
        original = mixed.activate

        @contextmanager
        def marked(*args):
            with original(*args) as proof:
                proof.update(offline=True)
                yield proof

        mixed.activate = marked
        with patch.object(joint.evidence.arrival, "capture") as capture_arm:
            with self.assertRaises(ValueError):
                mixed.collect(mixed.stream)
            capture_arm.assert_not_called()
        self.assertEqual(len(list(f.root.glob("*.attempt"))), 1)


if __name__ == "__main__":
    unittest.main()
