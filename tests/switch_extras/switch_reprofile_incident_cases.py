"""Interrupt the actual local collector using synthetic rank exports only."""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), str(Path(__file__).parent), *sys.path]):
    import switch_reprofile as collector
    import switch_reprofile_incident as incidents
    import switch_screen_usage_cases as usage
    import switch_screen_reprofile_cases as fixture
    from switch_trial import digest


def reseal(record, key):
    record[key] = digest({k: v for k, v in record.items() if k != key})


class Incidents(unittest.TestCase):
    def setUp(self):
        self.f, self.request, self.raw = usage._fixed()
        self.request["step"] = 1
        self.raw["request_sha256"] = self.pin = digest(self.request)
        usage.ScreenUsage().assess(self.f, self.request, self.raw)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.driver = fixture.FundedTrial()

    def collect(self, failed=True):
        @contextmanager
        def abort(*_):
            yield
            raise RuntimeError("private diagnostic detail")

        raw = collector.collect(
            self.root / "after",
            run_id="offline_1",
            identity_sha256=self.f.policy["runtime_sha256"],
            treatment_sha256=self.request["candidate"],
            expected_ranks=4,
            step=self.driver.step,
            capture=abort if failed else self.driver.capture,
            warmup=1,
            prefill=1,
            decode=2,
        )
        self.assertEqual(raw["status"], "failed" if failed else "collected")
        self.assertEqual(raw, json.loads((self.root / "after" / "receipt.json").read_bytes()))
        return raw

    def incident(self, raw=None, **changes):
        kwargs = dict(
            request=self.request,
            receipt=self.raw,
            run_id="offline_1",
            phase="decode",
            stage="collect",
            error_type="RuntimeError",
            released=True,
            collector=raw,
        )
        return incidents.build(**dict(kwargs, **changes))

    def test_collector_export_failure_is_bound_and_redacted(self):
        raw = self.collect()
        self.assertEqual(raw["stage"], "export")
        result = self.incident(raw)
        self.assertIsNone(incidents.verify(result, self.pin, self.raw))
        self.assertIsNone(incidents.verify(result, self.pin))
        self.assertNotIn("private diagnostic", json.dumps(result))
        self.assertNotIn("requests", json.dumps(result))
        self.assertEqual(result["collector_sha256"], raw["receipt_sha256"])
        new = self.incident(raw, stage="release", released=False)
        self.assertNotEqual(result["incident_sha256"], new["incident_sha256"])
        self.assertEqual(
            incidents.identities(new) & incidents.identities(result),
            {result["run_sha256"], raw["receipt_sha256"]},
        )
        raw["completed_steps"] = 1
        self.assertEqual(result["collector"]["completed_steps"], 4)
        with self.assertRaisesRegex(ValueError, "collector digest"):
            self.incident(raw)

    def test_step_phase_runtime_topology_and_signatures_after_redigest(self):
        raw = self.collect()
        for change in (
            dict(stage="start"),
            dict(completed_steps=3),
            dict(completed_steps=True),
            dict(error_type="private detail"),
            dict(stage="injected"),
            dict(extra="private path"),
            dict(deployment_permitted=True),
        ):
            changed = dict(raw, **change)
            reseal(changed, "receipt_sha256")
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.incident(changed)
        for key, value in (
            ("run_id", "another"),
            ("expected_ranks", 2),
            ("identity_sha256", digest("other runtime")),
            ("treatment_sha256", digest("other candidate")),
        ):
            changed = dict(raw, plan=dict(raw["plan"], **{key: value}))
            reseal(changed, "receipt_sha256")
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.incident(changed)
        with self.assertRaises(ValueError):
            self.incident(raw, stage="compare")

    def test_activation_without_collector_and_deduplication(self):
        result = self.incident(stage="activation", error_type="private detail", released=False)
        self.assertEqual(result["error_type"], "Exception")
        self.assertNotIn("private detail", json.dumps(result))
        second = self.incident(stage="release", released=False, run_id="offline_2")
        self.assertTrue(incidents.identities(result).isdisjoint(incidents.identities(second)))
        for key, value in (
            ("run_id", "../not-allowed"),
            ("phase", "warmup"),
            ("stage", "compare"),
            ("released", 0),
            ("stage", "unchecked"),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.incident(**{key: value})
        with self.assertRaises(ValueError):
            incidents.verify(result, digest("another"))
        result["released"] = True
        with self.assertRaises(ValueError):
            incidents.verify(result, self.pin)

    def test_last_arm_identity_or_digest_drift_fails(self):
        event = self.incident()
        for edit in ("runtime", "treatment", "sample", "released", "ranks", "timing", "after"):
            receipt = deepcopy(self.raw)
            last = receipt["cells"][-1]["pairs"][-1][0]
            if edit == "runtime":
                last["runtime_sha256"] = digest("different")
            elif edit == "treatment":
                last["activation"] = deepcopy(self.request["control"])
            elif edit == "sample":
                last["sample_id"] = receipt["cells"][0]["pairs"][0][0]["sample_id"]
            elif edit == "released":
                last["released"] = False
            elif edit == "ranks":
                del last["rank_proofs"]["2"]
            elif edit == "timing":
                last["requests"][0]["end_ms"] += 1
            else:
                receipt["after_profile_sha256"] = digest("after")
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                incidents.verify(event, self.pin, receipt)
            if edit != "timing":
                with self.assertRaises(ValueError):
                    self.incident(receipt=receipt)

    def test_collected_postprocessing_failure_rechecks_windows(self):
        raw = self.collect(False)
        event = self.incident(raw, stage="attribution")
        self.assertIn(raw["profile"]["evidence_sha256"], incidents.identities(event))
        incidents.verify(self.incident(raw, stage="release", released=False), self.pin, self.raw)
        for edit in ("phase", "clock", "binary", "inputs", "ranks", "script", "signature"):
            changed = deepcopy(raw)
            if edit == "phase":
                changed["windows"][1][0]["phase"] = "decode"
            elif edit == "clock":
                changed["windows"][1][0]["end_ns"] -= 1
            elif edit == "binary":
                changed["raw_sha256"].pop()
            elif edit == "inputs":
                changed["profile"]["inputs"][0]["sha256"] = digest("other")
            elif edit == "ranks":
                changed["profile"]["observed_ranks"] = 2
            elif edit == "script":
                changed["collector_sha256"] = digest("other")
            else:
                changed["profile"]["evidence_sha256"] = digest("other")
            reseal(changed, "receipt_sha256")
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.incident(changed, stage="compare")

    def test_mixed_arms_bind_candidate_cards_not_control_cards(self):
        f, request, receipt = usage._arrivals()
        request["step"] = 0
        receipt["request_sha256"] = digest(request)
        usage.ScreenUsage().assess(f, request, receipt)
        result = self.incident(request=request, receipt=receipt)
        self.assertEqual(result["devices"], 2)
        self.assertEqual(result["runtime_sha256"], f.policy["runtime_sha256"])
        incidents.verify(result, digest(request), receipt)


if __name__ == "__main__":
    unittest.main()
