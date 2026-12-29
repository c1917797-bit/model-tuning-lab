"""Real concurrent CPU callbacks only, with no external service or hardware."""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_capture as cap
    from switch_tuning import evaluate, plan, metrics
    from switch_trial import digest
finally:
    sys.path.pop(0)


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        agents = self.root / ".agents"
        agents.mkdir()
        (agents / "skills.registry.yaml").write_text("skills: [{id: skill, status: stable}]")
        (agents / "lesson-review.json").write_text("{}")
        self.ref = [
            dict(id=i, prompt_sha256=digest([i] * 32), answer_sha256=digest([i, i + 1, i + 2]))
            for i in range(16)
        ]
        self.case = json.loads((ROOT / "configs/switch_p0_cpu.json").read_text())
        self.case.update(
            protocol="paired-stream-v1",
            budget=1,
            repeats=3,
            candidates={"chunk": self.case["candidates"]["chunk"]},
            runtime_sha256=digest("cpu fixture"),
            dataset_sha256=digest(self.ref),
        )
        self.activated, self.released = [], []
        self.mode = "normal"

    @contextmanager
    def activate(self, arm, cfg, sample_id):
        self.arm = arm
        self.activated.append(sample_id)
        self.group = threading.Barrier(16, timeout=1)
        try:
            proof = digest([sample_id, arm, cfg])
            if self.mode == "stale":
                proof = "1" * 64
            if self.mode == "missing":
                proof = None
            yield dict(
                sample_id=sample_id,
                activation=cfg,
                runtime_sha256=self.case["runtime_sha256"],
                proof_sha256=proof,
            )
        finally:
            self.released.append(sample_id)

    def stream(self, idx, sid, deadline, cancel):
        self.group.wait()
        if self.mode == "lost" and idx == 0:
            return
        if self.mode == "timeout":
            while not cancel.is_set() and time.perf_counter_ns() < deadline:
                cancel.wait(0.002)
            return
        for offset in range(3):
            token = idx + offset
            if self.mode == "drift" and idx == 0 and self.arm == "chunk":
                token += 1
            yield {"token_id": token}
        yield dict(
            id=idx,
            sample_id=sid,
            prompt_sha256=self.ref[idx]["prompt_sha256"],
            input_tokens=32,
            finish="length" if self.mode == "length" else "stop",
        )
        if self.mode == "late" and idx == 0:
            yield {"token_id": 88}

    def collect(self, **kw):
        return cap.collect(
            self.case, "chunk", self.ref, self.activate, self.stream, root=self.root, **kw
        )

    def test_complete_real_parallel_callbacks(self):
        rec = self.collect()
        self.assertEqual(self.activated, self.released)
        self.assertEqual(len(set(self.activated)), 8)
        self.assertEqual(evaluate(self.case, "chunk", rec)["hard_failures"], [])
        self.assertEqual(plan(self.case, [rec], root=self.root)["next_action"], "budget_review")
        for idx, pair in enumerate(rec["rounds"]):
            self.assertEqual(
                [x["arm"] for x in pair], ["chunk", "control"] if idx % 2 else ["control", "chunk"]
            )
            for batch in pair:
                result, _ = metrics(batch, self.case["target"], self.ref)
                rows = batch["requests"]
                self.assertEqual(len(rows), 16)
                self.assertAlmostEqual(
                    result["throughput_tps"], 48000 / max(r["end_ms"] for r in rows)
                )
                self.assertEqual(result["ttft_ms"], max(r["first_ms"] for r in rows))
                self.assertEqual(
                    result["tpot_ms"], max((r["last_ms"] - r["first_ms"]) / 2 for r in rows)
                )
        with self.assertRaisesRegex(ValueError, "budget"):
            self.collect(history=[rec])
        bad = deepcopy(rec)
        del bad["rounds"][0][0]["proof_sha256"]
        with self.assertRaisesRegex(ValueError, "activation"):
            cap.verify_capture(self.case, "chunk", bad)

    def test_reject_bad_endings_and_outputs(self):
        for mode, reason in (("length", "termination"), ("drift", "quality")):
            self.mode = mode
            rec = self.collect()
            result = evaluate(self.case, "chunk", rec)
            self.assertIn(reason, result["hard_failures"])
            self.assertIsNone(result["margins"])
            self.assertEqual(
                plan(self.case, [rec], root=self.root)["next_action"], "quality_review"
            )

    def test_batch_failure_always_exits_lease(self):
        for mode in ("missing", "stale", "lost", "late", "timeout"):
            self.mode = mode
            with self.assertRaises(ValueError):
                self.collect(timeout_s=0.15 if mode == "timeout" else 3)
            self.assertEqual(self.activated, self.released)

    def test_budget_and_reference_before_activation(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            self.collect(max_requests=127)
        self.ref[0]["id"] = 1
        with self.assertRaisesRegex(ValueError, "reference"):
            self.collect()
        self.assertEqual(self.activated, [])


if __name__ == "__main__":
    unittest.main()
