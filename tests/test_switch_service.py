"""Service adapter unit cases. The HTTP transport is always replaced in this suite."""
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import switch_service as service


class ServiceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "case.switch-admission.json"
        self.cfg = dict(base_url="http://127.0.0.1:8000", model="qwen",
                        active_implementations=["test-service"], runtime_sha256="c"*64,
                        control=64, candidates=[32], admission=str(self.path))
        self.case = dict(service=self.cfg)
        self.schedule = service.service_schedule(self.case)
        self.plan = "a"*64
        now = datetime.now(timezone.utc)
        self.proof = dict(schema="switch-admission/v1", approved=True, dedicated=True,
                          physical_verified=True, node="cch910/ma", hostname="fixture",
                          active_implementations=["test-service"],
                          model="qwen", base_url=self.cfg["base_url"], selected_index=0,
                          plan_sha256=self.plan, physical_evidence_sha256="b"*64,
                          devices=[2], runtime_sha256="c"*64, model_card_sha256="d"*64,
                          valid_from=(now-timedelta(seconds=5)).isoformat(),
                          valid_until=(now+timedelta(minutes=30)).isoformat())
        self.approve()
        self.factor = .9
        self.mode = "normal"
        self.calls = []
        self.mock("switch_service.platform.node", return_value="fixture")
        self.mock("switch_service.platform.system", return_value="Linux")
        self.transport = self.mock("switch_service.client.request", side_effect=self.respond)

    def mock(self, name, **kwargs):
        patcher = patch(name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def approve(self, **args):
        self.proof.update(args)
        self.path.write_text(json.dumps(self.proof), encoding="utf-8")

    def respond(self, address, timeout, model, body=None):
        if not body:
            return "d"*64
        cap = json.loads(body)["max_tokens"]
        self.calls.append(cap)
        candidate = cap == 32
        if candidate and self.mode == "timeout":
            raise TimeoutError
        correct = not (candidate and self.mode == "bad")
        factor = self.factor if candidate else 1
        hashed = service.client.digest(service.client.REFERENCE.encode()) if correct else "9"*64
        return dict(ttft_ms=10*factor, tpot_ms=2*factor, e2e_ms=38*factor,
                    completion_tokens=12, prompt_tokens=40+int(candidate and self.mode == "drift"),
                    content_chunks=8, finish_reason="stop", correct=correct, stream_sha256="e"*64,
                    answer_sha256=hashed, trimmed_sha256=hashed)

    def execute(self):
        return service.service_run(self.case, self.schedule, 0, self.plan)

    def evaluate(self, receipt):
        return service.service_result(self.case, self.schedule, 0, self.plan, receipt)

    def test_schedule(self):
        self.assertEqual(self.schedule["features"], [[.25]])
        self.assertEqual(self.schedule["control_features"], [.5])
        self.cfg.update(knob="top_k", control=-1, candidates=[2, 4])
        schedule = service.service_schedule(self.case)
        self.assertEqual(schedule["control_features"], [0])
        self.assertEqual(schedule["candidates"][1], {"top_k": 4, "max_tokens": 64})
        for bad in ([], [1, 1], [True], [-1], [129]):
            with self.assertRaises(ValueError):
                service.service_schedule(dict(service=dict(self.cfg, candidates=bad)))

    def test_bound_pair(self):
        receipt = self.execute()
        outcome = self.evaluate(receipt)
        self.assertEqual(self.calls, [64]*4 + [32]*4)
        self.assertEqual(outcome["status"], "accepted")
        self.assertAlmostEqual(outcome["gain"], 1/.9 - 1)
        self.assertAlmostEqual(outcome["margins"][0], .15)
        self.assertEqual(min(outcome["margins"]), 0)
        self.assertFalse(outcome["deployment_permitted"])
        self.assertEqual(outcome["evidence"], service.sha(receipt))

    def test_low_speed_and_failed_candidate(self):
        self.factor = 1.2
        rejected = self.evaluate(self.execute())
        self.assertEqual(rejected["status"], "rejected")
        self.assertLess(rejected["gain"], 0)
        for mode, status in (("bad", "rejected"), ("timeout", "failed"), ("drift", "inconclusive")):
            self.mode = mode
            result = self.evaluate(self.execute())
            self.assertEqual(result["status"], status)
            self.assertIsNone(result["margins"])
            self.assertIsNone(result["gain"])

    def test_no_live_request_without_bound_approval(self):
        self.path.unlink()
        with self.assertRaises(ValueError):
            self.execute()
        for change in (dict(approved=False), dict(dedicated=False), dict(hostname="elsewhere"),
                       dict(plan_sha256="b"*64), dict(physical_verified=False),
                       dict(devices=[]), dict(node="ch310/ma"), dict(selected_index=1),
                       dict(active_implementations=["inactive"]), dict(runtime_sha256="0"*64),
                       dict(valid_from="2019-01-01T00:00:00+00:00",
                            valid_until="2019-01-01T00:30:00+00:00")):
            old = self.proof.copy()
            self.approve(**change)
            with self.assertRaises(ValueError):
                self.execute()
            self.proof = old
        self.transport.assert_not_called()

    def test_failed_control_and_admission_drift(self):
        self.approve(model_card_sha256="f"*64)
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(self.calls)
        self.approve(model_card_sha256="d"*64)
        self.transport.side_effect = ["d"*64, "d"*64, TimeoutError()]
        receipt = self.execute()
        self.assertIsNone(receipt["candidate"])
        self.assertEqual(self.evaluate(receipt)["status"], "failed")
        self.approve(runtime_sha256="0"*64)
        with self.assertRaises(ValueError):
            self.evaluate(receipt)

    def test_receipt_tampering(self):
        receipt = self.execute()
        for change in (lambda r: r.update(plan_sha256="f"*64),
                       lambda r: r.update(candidate=r["control"]),
                       lambda r: r["candidate"]["metrics"].update(quality=0),
                       lambda r: r["candidate"]["server"].update(base_url="http://127.0.0.1:9")):
            bad = deepcopy(receipt)
            change(bad)
            with self.assertRaises(ValueError):
                self.evaluate(bad)
