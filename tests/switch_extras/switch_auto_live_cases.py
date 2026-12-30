"""One CPU workflow from two real inventories through live callbacks, veto and replay."""

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import switch_auto_stream_cases as fx


class LivePair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = patch.object(sys, "path", [fx.SCRIPTS, *sys.path])
        path.start()
        cls.addClassCleanup(path.stop)
        import switch_pair_auto as app
        import switch_auto_review as review

        cls.app, cls.review = app, review
        t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        cls.old, cls.new = (Path(t.name) / p for p in ("old", "new"))
        for seed, root in enumerate((cls.old, cls.new), 49):
            fx.make_bundle(root, seed=seed)
        # Both bundles stay immutable. Share their 714 full tokenizations, never
        # the decoder, observations, context or result directory.
        cls.prepared = app._prepare(dict(source=cls.old, target=cls.new))

    def setUp(self):
        import torch

        app, new = self.app, self.new
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.out = Path(t.name) / "out"
        before = torch.get_num_threads()
        self.addCleanup(lambda: self.assertEqual(torch.get_num_threads(), before))
        prepare = patch.object(app, "_prepare", return_value=self.prepared)
        prepare.start()
        self.addCleanup(prepare.stop)
        self.calls, self.closed, self.fault = [], [], None
        test = self

        class Decoder:
            limit = 100000

            def preflight(self, *args):
                pass

            def forward(self, ids, *, optimized, mask, cached, cache):
                step = cache or 0
                if step == 0:
                    test.calls.append((self.root.name, optimized, len(ids)))
                if test.fault == "interrupt" and optimized:
                    raise KeyboardInterrupt
                if test.fault == "timeout" and not optimized and len(ids) == 5:
                    raise TimeoutError("do not publish")
                if test.fault == "drift" and optimized:
                    self.runner.optimized = False
                token = self.token + int(optimized and test.fault == "answer")
                if step >= 2 or (test.fault == "empty" and optimized):
                    token = self.end
                return SimpleNamespace(
                    argmax=lambda dim: SimpleNamespace(tolist=lambda: [token] * len(ids))
                ), step + 1

        class Runner(app.cpu.Runner):
            def acquire(self, name, suite):
                answers = {r["prompt"]: r["answer"] for r in suite}
                return app.quality.acquire(name, suite, lambda p, limit: answers[p]), dict(
                    requests=12, natural_stops=12
                )

            def measure(self, cfg, prompt):
                return dict(
                    latency_ns=900 if cfg["optimized"] else 1000,
                    profile_ns=dict(lm_head=200),
                    answers_sha256="b" * 64,
                )

            def generate(self, *args):
                raise AssertionError("no buffered callback in live mode")

        @contextmanager
        def opened(root, manifest, audit, backend, identities, *, low_peak=False):
            from tokenizers import Tokenizer

            enc = Tokenizer.from_file(str(root / "tokenizer.json"))
            model = Decoder()
            model.root = root
            model.end = enc.token_to_id("<|im_end|>")
            model.token = enc.encode("A", add_special_tokens=False).ids[0]
            model.metadata = dict(weights_sha256=manifest["weights_sha256"])
            if test.fault == "model" and root == new:
                model.metadata["weights_sha256"] = "0" * 64
            model.runner = runner = Runner(model, enc, {model.end}, 0, "native")
            if test.fault == "input" and root == new:
                encode = runner.ids
                runner.ids = lambda text: encode(text)[:-1]
            try:
                yield runner
            finally:
                test.closed.append((root.name, runner.optimized))

        for p in (
            patch.object(app.cpu, "choose", return_value="native"),
            patch.object(app.cpu, "open_model", opened),
        ):
            p.start()
            self.addCleanup(p.stop)

    def invoke(self, groups=4):
        return self.app.run(
            self.old,
            self.new,
            self.out,
            business=True,
            threads=1,
            max_groups=groups,
            event_timeout_s=60,
        )

    def test_pair_events_and_replay(self):
        stored = self.invoke()
        self.assertEqual(stored["record"]["action"], "business_partial")
        self.assertEqual(
            self.calls,
            [
                (m, o, b)
                for m, o in [("new", False), ("new", True), ("old", False)]
                for b in (1, 5, 8, 16)
            ],
        )
        root = next(self.out.iterdir())
        self.assertEqual(
            self.review.review(root, expect=stored["sha256"])["records"][0]["event_timeout_s"], 60
        )
        folder = root / "study-00000000" / "new_native"
        report = self.review.batch_progress(folder)
        for b in report["batches"]:
            live = b["sections"]["warmup_primary"]["live"]
            self.assertEqual(live["tpot_ms"]["n"], b["batch"])
            self.assertGreaterEqual(live["e2e_ms"]["p95"], live["ttft_ms"]["p95"])
        path = folder / "00000001.json"
        sample = json.loads(path.read_bytes())["measurement"]
        self.assertNotIn("<|im_start|>", path.read_text())
        self.assertNotIn("input_ids", sample["events"][0])
        sample["events"][0]["last_ns"] = 0
        with self.assertRaises(ValueError):
            self.app.workload._check(sample, 1, 512)

    def test_stop_changed_answer_before_old_benchmark_and_future_work(self):
        self.fault = "answer"
        first = self.invoke(2)
        self.assertEqual(first["record"]["action"], "answer_mismatch")
        self.assertEqual(len(self.calls), 3)
        self.assertEqual([x[0] for x in self.closed], ["old", "new"])
        self.assertEqual(self.invoke(2)["record"]["action"], "review_previous_failure")
        self.assertEqual(len(self.calls), 3)
        root = next(self.out.iterdir())
        self.assertEqual(self.review.review(root)["records"][0]["batch_veto"]["batch"], 1)
        first["record"]["batch_veto"]["batch"] = 5
        first["sha256"] = self.app.digest(first["record"])
        (root / "00000000.json").write_text(json.dumps(first))
        with self.assertRaisesRegex(ValueError, "changed live CPU veto"):
            self.review.review(root)

    def test_empty_stop_no_false_latency(self):
        self.fault = "empty"
        self.assertEqual(self.invoke(1)["record"]["action"], "review_truncation")
        root = next(self.out.iterdir()) / "study-00000000" / "new_optimized"
        section = self.review.batch_progress(root)["batches"][0]["sections"]["warmup_primary"]
        self.assertEqual(section["live"]["ttft_ms"]["n"], 0)
        self.assertIsNone(section["post_first_share"])

    def test_timeout_isolated_and_retry(self):
        self.fault = "timeout"
        first = self.invoke()["record"]
        self.assertEqual(first["action"], "business_blocked")
        self.assertEqual(
            first["progress"]["new_native"]["batches"][1]["error_type"], "TimeoutError"
        )
        self.fault = None
        self.assertEqual(self.invoke(2)["record"]["action"], "business_partial")
        self.assertEqual(len(self.review.review(next(self.out.iterdir()))["records"]), 2)

    def test_input_drift_drops_batch(self):
        self.fault = "input"
        row = self.invoke(1)["record"]
        self.assertEqual(row["action"], "business_blocked")
        self.assertEqual(row["progress"]["new_native"]["batches"][0]["completed_groups"], 0)

    def test_release_on_interruption(self):
        self.fault = "interrupt"
        with self.assertRaises(KeyboardInterrupt):
            self.invoke(1)
        self.assertEqual(self.closed, [("old", False), ("new", True)])
        self.fault = None
        self.assertEqual(self.invoke(1)["record"]["session"], 0)

    def test_wrong_model_does_not_generate(self):
        self.fault = "model"
        with self.assertRaisesRegex(ValueError, "changed CPU model"):
            self.invoke(1)
        self.assertFalse(self.calls)

    def test_configuration_drift_invalidates_activation(self):
        self.fault = "drift"
        with self.assertRaisesRegex(ValueError, "live CPU arm changed"):
            self.invoke(1)
        self.assertEqual(self.closed[-1], ("new", True))
