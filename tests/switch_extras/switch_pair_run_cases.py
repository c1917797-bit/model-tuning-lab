"""A complete offline switch with both real local decoder families and negative controls."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_checkpoint_cases as tiny

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")


class PairRun(unittest.TestCase):
    def setUp(self):
        path = patch.object(sys, "path", [SCRIPTS, *sys.path])
        path.start()
        self.addCleanup(path.stop)
        import switch_pair_run as flow

        self.flow = flow
        self.f = tiny.CheckpointTests()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.out = self.f.root / "ledger"

    def test_config_and_overscope_remain_unmeasured(self):
        f = self.f
        files = [p / "config.json" for p in (f.src, f.dst)]
        record = self.flow.run(*files, self.out)
        summary = self.flow.summary(record)
        self.assertEqual(summary["action"], "need_checkpoints")
        self.assertIsNone(summary["arms"])
        self.assertFalse(summary["quality_evidence"] or summary["performance_evidence"])
        self.assertEqual([x["batch"] for x in summary["fixed_batch_matrix"]], [1, 5, 8, 16])
        self.assertEqual(self.flow.run(*files, self.out, replay=record["sha256"]), record)
        with self.assertRaises(ValueError):
            self.flow.run(*files, self.out, replay="0" * 64)
        with self.assertRaises(ValueError):
            self.flow.run(f.src, f.dst, f.src / "results")
        with patch.object(self.flow.engines, "eligible", return_value=False):
            self.assertEqual(
                self.flow.summary(self.flow.run(f.src, f.dst, self.out))["action"],
                "outside_cpu_scope",
            )

    def test_changed_tokenizer_and_rejected_catalog_precede_forward(self):
        f = self.f
        f.tokens(f.dst, 3)
        with patch.object(self.flow.engines, "load", side_effect=AssertionError):
            row = self.flow.summary(self.flow.run(f.src, f.dst, self.out))
            self.assertEqual(row["action"], "review_tokenizer")
            self.assertIsNone(row["selected"])
            case, catalog = f.root / "case.json", f.root / "catalog.json"
            tiny.write(case, f.case)
            tiny.write(catalog, dict(f.catalog, reviewed=False))
            row = self.flow.summary(
                self.flow.run(f.src, f.dst, self.out, case=case, catalog=catalog)
            )
            self.assertEqual(row["action"], "reject")

    def test_labels_and_loss_even_when_aggregate_ties(self):
        qa = self.flow.quality
        rows = [dict(category="a", input_ids=[i, 1], expected_ids=[1, 2, 3, 4]) for i in [3, 4]]
        hit, miss = map(qa.digest, ([1, 2, 3, 4], [1, 2, 3, 5]))
        answers = [
            dict(old_native=hit, new_native=miss, new_last=miss),
            dict(old_native=miss, new_native=hit, new_last=hit),
        ]
        report = qa.summarize(rows, [answers] * 3)
        self.assertFalse(report["passed"])
        self.assertIn("old_native_to_new_native_regression", report["reasons"])
        self.assertEqual(report["pairs"]["old_native_to_new_native"]["verdict"], "within_limits")
        answers[0].update(new_native=hit, new_last=hit)
        self.assertTrue(qa.summarize(rows, [answers] * 3)["passed"])
        answers[1].update(new_last=miss)
        self.assertFalse(qa.summarize(rows, [answers] * 3)["passed"])

    def test_bad_labels_not_promoted_and_cannot_time(self):
        f = self.f
        facts = dict(context=dict(test="quality"), action="quality_veto")
        stored = self.flow.memory.ledger(
            self.out, facts, [], lambda: self.fail("unexpected timing")
        )
        self.assertIsNone(stored["record"]["measured"])
        self.assertIsNone(stored["record"]["decision"]["selected"])
        suite = f.root / "labels.jsonl"
        manifests = self.flow.inventory.intake(f.src, f.dst)["manifests"]
        row = dict(category="a", input_ids=[0, 1], expected_ids=[0] * 4)
        for obj in [
            row,
            dict(row, input_ids=[3, 4]),
            dict(row, input_ids=[1, 0], expected_ids=[1]),
        ]:
            suite.write_text(json.dumps(row) + "\n" + json.dumps(obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.flow.quality.probes(manifests, f.dst, suite)


class PairRecall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import switch_pair_timing_cases as fixture

        fixture.PairTiming.setUpClass()
        cls.addClassCleanup(fixture.PairTiming.doClassCleanups)
        cls.inputs = fixture.PROMPTS
        cls.trial = fixture.PairTiming()
        cls.trial.setUp()
        import switch_pair_memory as memory

        cls.memory = memory
        cls.root = cls.trial.measure()
        cls.facts = dict(
            context=dict(test="pair"),
            action="measure",
            weights={k: v["weights_sha256"] for k, v in cls.root["models"].items()},
            quality=dict(
                answers=[
                    {r["arm"]: r["answer_sha256"] for r in p["rounds"][0]}
                    for p in cls.root["prompts"]
                ]
            ),
        )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_replay_duplicate_and_fresh_confirmation(self):
        def run(acquire, replay=None):
            return self.memory.ledger(self.folder, self.facts, self.inputs, acquire, replay=replay)

        first = run(lambda: self.root)
        self.assertEqual(first["record"]["decision"]["action"], "need_independent_confirmation")
        with self.assertRaises(ValueError):
            run(lambda: self.root)
        latest = run(self.trial.measure)
        self.assertEqual(latest["record"]["previous"], first["sha256"])
        self.assertEqual(latest["record"]["decision"]["selected"], "new_last")
        self.assertEqual(run(lambda: self.fail("retimed"), first["sha256"]), first)
        self.assertEqual(run(lambda: self.fail("retimed"), latest["sha256"]), latest)
        path = next(self.folder.rglob("00000000.json"))
        row = json.loads(path.read_bytes())
        row["record"]["decision"]["selected"] = "new_last"
        tiny.write(path, row)
        with self.assertRaises(ValueError):
            run(lambda: self.fail("retimed"), latest["sha256"])

    def test_clock_output_drift_never_learns_a_gain(self):
        altered = deepcopy(self.facts)
        altered["quality"]["answers"][0]["old_native"] = "f" * 64
        result = self.memory.decide(altered, self.root, [], self.inputs)
        self.assertEqual(result["action"], "timing_binding_failure")
        self.assertIsNone(result["observed"])
        self.assertIsNone(result["selected"])
        self.memory.ledger(self.folder, altered, self.inputs, lambda: self.root)
        later = self.memory.ledger(
            self.folder, altered, self.inputs, lambda: self.fail("reused a veto")
        )
        self.assertEqual(later["record"]["decision"]["action"], "review_previous_failure")
        self.assertIsNone(later["record"]["measured"])

    def test_partially_reused_clocks_are_not_independent_trials(self):
        raw = self.trial.measure()
        self.memory.ledger(self.folder, self.facts, self.inputs, lambda: raw)
        copy = self.trial.measure()
        copy["prompts"][0]["rounds"][0] = raw["prompts"][0]["rounds"][0]
        with self.assertRaisesRegex(ValueError, "duplicated CPU clocks"):
            self.memory.ledger(self.folder, self.facts, self.inputs, lambda: copy)
