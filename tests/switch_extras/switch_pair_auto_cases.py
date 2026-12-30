"""End-to-end CPU generation from two local binary hybrid models."""

from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import switch_auto_stream_cases as fx


def scripted(root, scale):
    """Fixed test decoder with a known answer followed by an explicit stop."""
    from safetensors.torch import load_file, save_file
    import tokenizers
    import torch

    fx.make_bundle(root, dtype="bfloat16")
    tok = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
    end = tok.token_to_id("<|im_end|>")
    a, nl = (tok.encode(c, add_special_tokens=False).ids[0] for c in ("A", "\n"))
    for f in root.glob("*.safetensors"):
        raw = {n: torch.zeros_like(x) for n, x in load_file(f).items()}
        for name, value in raw.items():
            if name.endswith("embed_tokens.weight"):
                value[nl, 0] = scale
                value[a, 1] = scale
            elif name == "lm_head.weight":
                value[a, 0] = 1
                value[end, 1] = 1
        save_file(raw, f)


class ActivePair(unittest.TestCase):
    def setUp(self):
        path = patch.object(sys, "path", [fx.SCRIPTS, *sys.path])
        path.start()
        self.addCleanup(path.stop)
        import switch_pair_auto as app

        self.app = app
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.src, self.dst, self.out, self.labels = (
            self.root / p for p in ("old", "new", "out", "labels.jsonl")
        )
        self.labels.write_text(
            json.dumps(dict(question="Give the first capital letter.", answer="A")) + "\n"
        )

    def test_auto_two_dirs_quality_failure_and_memory(self):
        import torch

        before = torch.get_num_threads()
        for d, seed in ((self.src, 723), (self.dst, 724)):
            fx.make_bundle(d, seed=seed)

        def run():
            return self.app.run(self.src, self.dst, self.out, threads=1)["record"]

        one = run()
        self.assertEqual(one["action"], "quality_veto")
        self.assertFalse(one["device_requested"] or one["deployment_permitted"])
        self.assertNotIn("tuning", one)
        self.assertTrue(one["diagnosis"]["latency_ns"] > 0)
        self.assertEqual(set(one["answers"]), {"old_native", "new_native", "new_optimized"})
        self.assertEqual(run()["action"], "review_previous_failure")
        self.assertEqual(torch.get_num_threads(), before)
        import switch_auto_review as audit

        result = audit.review(next(self.out.iterdir()))["records"]
        self.assertIn("dominant", result[0]["diagnosis"])
        self.assertEqual(result[1]["action"], "review_previous_failure")

    def test_grade_then_tune_and_learn_with_actual_binary_weights(self):
        scripted(self.src, 1)
        scripted(self.dst, 2)

        def run():
            return self.app.run(self.src, self.dst, self.out, threads=2, labels=self.labels)

        first = run()
        rec = first["record"]
        self.assertTrue(rec["quality"]["passed"])
        self.assertEqual(rec["tuning"]["forward_calls"], 24)
        self.assertTrue(rec["tuning"]["rankings"])
        self.assertTrue(all(x["natural_stops"] == 3 for x in rec["stops"].values()))
        self.assertNotIn("Give the first capital", json.dumps(rec))
        second = run()["record"]
        self.assertEqual(second["previous"], first["sha256"])
        self.assertEqual(second["tuning"]["prior_observations"], 3)
        p = next(self.out.rglob("00000000.json"))
        import switch_auto_review as audit

        with patch.object(self.app.cpu, "open_model", side_effect=AssertionError):
            reviewed = audit.review(p.parent)
            self.assertEqual(len(reviewed["records"][0]["profiles"]), 3)
            self.assertEqual(reviewed["records"][1]["prior_observations"], 3)
            with self.assertRaisesRegex(ValueError, "unexpected final"):
                audit.review(p.parent, expect=first["sha256"])
            latest = p.with_name("00000001.json")
            before = latest.read_bytes()
            altered = json.loads(before)
            altered["record"]["tuning"]["trials"][0]["gain"] = 0.99
            altered["sha256"] = self.app.digest(altered["record"])
            latest.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "CPU search result drift"):
                audit.review(p.parent)
            latest.write_bytes(before)
        first["record"]["action"] = "promote"
        p.write_text(json.dumps(first))
        with self.assertRaisesRegex(ValueError, "changed CPU experiment history"):
            run()

    def test_configs_cannot_start_forward_or_measure(self):
        from switch_large_layout_cases import fixture

        for p in (self.src, self.dst):
            p.write_text(json.dumps(fixture()))
        with patch.object(self.app.cpu, "open_model", side_effect=AssertionError):
            data = self.app.run(self.src, self.dst, self.out, threads=1)
        summary = self.app.summary(data)
        self.assertEqual(summary["action"], "need_checkpoints")
        self.assertFalse(summary["quality_scores"] or summary["business_measured"])
        self.assertGreater(summary["capacity_candidates"], 0)
        self.assertEqual(summary["measured_forwards"], 0)
        import switch_auto_review as audit

        review = audit.review(next(self.out.iterdir()), expect=data["sha256"])
        self.assertEqual(review["records"][0]["action"], "need_checkpoints")
        self.assertFalse(review["deployment_permitted"])

    def test_bad_trials_and_budget_limited_baselines(self):
        native = dict(threads=4, optimized=False)
        result = dict(performance_pass=False, selected=native)
        configs = self.app._business_settings(result, 4)
        self.assertEqual(configs["new_native"], native)
        self.assertEqual(configs["new_optimized"], dict(threads=4, optimized=True))
        result.update(performance_pass=True, selected=dict(threads=2, optimized=False))
        self.assertEqual(
            self.app._business_settings(result, 4)["new_optimized"], result["selected"]
        )
        result.update(selected=native)
        with self.assertRaisesRegex(ValueError, "duplicate fixed-batch"):
            self.app._business_settings(result, 4)
        rows = []
        for i, action in enumerate(
            ("incomplete", "quality_veto", "short_budget", "retain_native", "cpu_candidate_only")
        ):
            rows.append(
                dict(
                    record=dict(
                        action=action,
                        context={"business": False},
                        tuning=dict(
                            action="cpu_candidate_only" if i < 3 else action,
                            history_entry={"index": i},
                        ),
                    )
                )
            )
        self.assertEqual(list(self.app._priors(rows)), [{"index": 3}, {"index": 4}])
        rows[-1]["record"].update(
            context=dict(business=True), business=dict(consistent_speedup=False)
        )
        self.assertEqual(list(self.app._priors(rows)), [{"index": 3}])

    def test_quality_veto_before_business_work(self):
        from unittest.mock import MagicMock

        app = self.app
        runner = MagicMock()
        runner.model.metadata = {}
        runner.generations, runner.prefills, runner.decodes = 12, 3, 3
        runner.acquire.return_value = ({}, dict(natural_stops=12, requests=12))
        row = dict(context=dict(business=True, backend="native", threads=1))
        roots = dict(source=self.src, target=self.dst)
        manifest = {s: dict(weights_sha256=s) for s in roots}
        ids = dict.fromkeys(roots)
        audits = {s: dict(requests={"abc": dict(input_tokens=42)}) for s in roots}
        row["context"]["max_tokens"] = 36
        arms = {}
        for name in app.quality.ARMS:
            key = "source" if name == "old_native" else "target"
            arms[name] = dict(side=key, model_sha256=key, optimized=name == "new_optimized")
        with (
            patch.object(app.cpu, "open_model") as opened,
            patch.object(app.quality, "compare", return_value={"passed": False}),
            patch.object(app.workload, "acquire", side_effect=AssertionError),
        ):
            opened.return_value.__enter__.return_value = runner
            app._execute(
                roots,
                dict(manifests=manifest),
                dict(arms=arms),
                audits,
                ids,
                [{"prompt": "x"}],
                row,
                [],
                lambda _: None,
            )
        self.assertEqual(row["action"], "quality_veto")
        self.assertEqual(opened.call_count, 2)
        self.assertEqual(row["models"]["target"]["prefill_calls"], 3)
        runner.model.preflight.assert_not_called()
        runner.generate.assert_not_called()

    @contextmanager
    def _business(self, *, allow=True):
        from types import SimpleNamespace

        app = self.app
        for d, seed in ((self.src, 723), (self.dst, 724)):
            fx.make_bundle(d, seed=seed)
        widths = []
        state = SimpleNamespace(allow=allow)
        measures = []

        class Fake:
            generations = prefills = decodes = 0

            def acquire(self, name, suite):
                answers = {r["prompt"]: r["answer"] for r in suite}
                return app.quality.acquire(name, suite, lambda p, limit: answers[p]), dict(
                    requests=12, natural_stops=12
                )

            def measure(self, cfg, prompt):
                measures.append(cfg)
                return dict(
                    latency_ns=900 if cfg["optimized"] else 1000,
                    profile_ns=dict(lm_head=200),
                    answers_sha256="b" * 64,
                )

            def generate(self, prompts, cap):
                widths.append(len(prompts))
                if len(prompts) == 16 and not state.allow:
                    raise MemoryError("isolated width")
                return [dict(text="ok", token_count=1, stop=True, first_ns=1) for _ in prompts]

        @contextmanager
        def opened(root, manifest, audit, backend, identities, *, low_peak=False):
            self.assertTrue(low_peak)
            runner = Fake()
            runner.model = SimpleNamespace(
                metadata=dict(weights_sha256=manifest["weights_sha256"], low_peak=low_peak)
            )
            yield runner

        def run(**opts):
            return app.run(
                self.src, self.dst, self.out, business=True, low_peak=True, threads=1, **opts
            )

        with (
            patch.object(app.cpu, "choose", return_value="native"),
            patch.object(app.cpu, "open_model", opened),
        ):
            yield run, widths, measures, state

    def test_partial_business_resumes_per_width_and_reuses_timing_journal(self):
        import switch_auto_review as review

        app = self.app
        with self._business(allow=False) as (run, widths, measures, state):
            one = run(max_groups=4)
            self.assertEqual(one["record"]["action"], "business_blocked")
            self.assertEqual(widths, [1, 5, 8, 16] * 3)
            self.assertEqual(len(measures), 8)
            self.assertEqual(one["record"]["fresh_forwards"], 8)
            self.assertFalse(app.summary(one)["business_measured"])
            self.assertEqual(list(app._priors([one])), [])
            state.allow = True
            two = run(max_groups=1, widths=[16])
            self.assertEqual(two["record"]["action"], "business_partial")
            self.assertEqual(two["record"]["fresh_forwards"], 0)
            self.assertEqual(widths[-3:], [16, 16, 16])
            self.assertEqual(len(measures), 8)
            for report in two["record"]["progress"].values():
                self.assertEqual([x["completed_groups"] for x in report["batches"]], [1] * 4)
                self.assertEqual(report["attempts"][0]["group"], 0)
            folder = next(self.out.iterdir())
            self.assertEqual(
                review.review(folder, expect=two["sha256"])["records"][1]["action"],
                "business_partial",
            )
            live = folder / "study-00000000" / "new_native"
            summary = review.batch_progress(
                live, expect=two["record"]["progress"]["new_native"]["progress_sha256"]
            )
            self.assertEqual(summary["batches"][-1]["sections"]["warmup_primary"]["slots"], 16)
            self.assertEqual(summary["status"], "partial")
            self.assertFalse(summary["performance_evidence"])
            with self.assertRaisesRegex(ValueError, "progress pin"):
                review.batch_progress(
                    live, expect=one["record"]["progress"]["new_native"]["progress_sha256"]
                )
            # Losing a whole tail after the last stored receipt must not reset a width.
            (folder / "study-00000000" / "new_native" / "00000005.json").unlink()
            with self.assertRaises((ValueError, OSError)):
                run(max_groups=1)

    def test_review_pinned_receipt_rejects_missing_middle_group_before_next_call(self):
        import switch_auto_review as review

        with self._business() as (run, widths, _, _):
            first = run(max_groups=3)
            folder = next(self.out.iterdir())
            root = folder / "study-00000000" / "new_native"
            receipt = folder / "00000000.json"
            saved = receipt.read_bytes()
            for change in ("count", "status", "attempt", "binding"):
                altered = json.loads(saved)
                snapshot = altered["record"]["progress"]["new_native"]
                if change == "count":
                    snapshot["batches"][0]["completed_groups"] += 1
                elif change == "status":
                    snapshot["status"] = "complete"
                elif change == "attempt":
                    snapshot["attempts"][1]["token_counts"][0] += 1
                else:
                    snapshot["binding_sha256"] = "a" * 64
                altered["sha256"] = self.app.digest(altered["record"])
                receipt.write_text(json.dumps(altered), encoding="utf-8")
                with self.subTest(change=change), self.assertRaises(ValueError):
                    review.review(folder)
            receipt.write_bytes(saved)
            middle = root / "00000001.json"
            middle.unlink()
            with self.assertRaises((ValueError, OSError)):
                review.review(folder, expect=first["sha256"])
            with self.assertRaises((ValueError, OSError)):
                run(max_groups=1)
            self.assertEqual(len(widths), 9)

    def test_completed_measurements_must_match_journal_even_with_recomputed_business(self):
        import switch_auto_review as review

        app = self.app
        # A small synthetic schedule keeps this file-level test separate from the
        # full 1,988-group corpus test in switch_auto_workload_cases.
        prompts = {app.digest(i): "sample" for i in range(81)}
        with self._business() as (run, _, _, _):
            prepared = app._prepare(dict(source=self.src, target=self.dst))
            with (
                patch.object(app, "_prepare", return_value=prepared),
                patch.object(app.dataset, "corpus", return_value=prompts),
                patch.object(app.dataset, "SHA256", app.digest(prompts)),
                patch.object(app.dataset, "ROWS", 81),
                patch.object(app.dataset, "COMMON", 80),
            ):
                receipt = run()
                folder = next(self.out.iterdir())
                row = receipt["record"]
                self.assertTrue(review.review(folder)["records"][0]["business_measured"])
                data = row["raw_business"]["old_native"]["measurements"]
                data[1][0][0]["wall_ns"] += 1
                row["raw_business"]["old_native"] = app.workload._report(
                    "old_native", app.dataset._workload(prompts), row["context"]["max_tokens"], data
                )
                row["business"] = app.workload.compare(row["raw_business"])
                receipt["sha256"] = app.digest(row)
                (folder / "00000000.json").write_text(json.dumps(receipt), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "measurements differ"):
                    review.review(folder)

    def test_retry_after_business_interrupt_preserves_verified_frontier(self):
        import switch_auto_review as review

        def stop(phase):
            if phase == "fixed_new_optimized":
                raise OSError("transient interruption")

        with self._business() as (run, widths, measures, _):
            with self.assertRaises(OSError):
                run(max_groups=2, notify=stop)
            folder = next(self.out.iterdir())
            first = json.loads((folder / "00000000.json").read_bytes())
            self.assertEqual(first["record"]["action"], "incomplete")
            self.assertFalse(list(self.app._priors([first])))
            row = run(max_groups=1)["record"]
            self.assertEqual(row["session"], 0)
            self.assertEqual(widths, [1, 5, 8, 1, 1])
            self.assertEqual(len(measures), 8)
            self.assertEqual(row["progress"]["new_native"]["last_index"], 3)
            self.assertEqual(review.review(folder)["records"][-1]["action"], "business_partial")

    def test_drift_during_interruption_cannot_reuse_old_groups_even_after_restore(self):
        with self._business() as (run, widths, measures, _):
            path = self.dst / "config.json"
            original = path.read_bytes()

            def stop(phase):
                if phase == "fixed_new_optimized":
                    path.write_bytes(original + b" ")
                    raise OSError("interrupted during model change")

            with self.assertRaises(OSError):
                run(max_groups=2, notify=stop)
            path.write_bytes(original)
            row = run(max_groups=1)["record"]
            self.assertEqual(row["session"], 1)
            self.assertEqual(widths, [1, 5, 1, 1, 1])
            self.assertEqual(len(measures), 16)
            self.assertEqual(row["progress"]["new_native"]["last_index"], 1)

    def test_receipt_write_failure_never_publishes_invalid_json_or_clobbers(self):
        app = self.app
        row = dict(sequence=0)
        with patch.object(app.json, "dump", side_effect=OSError("interruption")):
            with self.assertRaises(OSError):
                app._store(self.root, row)
        self.assertFalse((self.root / "00000000.json").exists())
        first = app._store(self.root, row)
        with self.assertRaises(FileExistsError):
            app._store(self.root, dict(row, changed=True))
        self.assertEqual(json.loads((self.root / "00000000.json").read_bytes()), first)

    def test_budget_and_width_validation_before_intake(self):
        for opts in (
            dict(max_groups=1),
            dict(widths=[16]),
            dict(business=True, widths=[5, 5]),
            dict(business=True, widths=[True]),
            dict(business=True, max_groups=0),
        ):
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "invalid CPU budget"):
                self.app.run(self.src, self.dst, self.out, **opts)

    def test_memory_and_stop_contracts(self):
        cpu = self.app.cpu
        self.assertEqual(
            cpu._reclaimable(
                dict(
                    total_active_file=150,
                    total_inactive_file=50,
                    total_mapped_file=30,
                    total_dirty=10,
                    active_file=300,
                )
            ),
            80,
        )
        self.assertEqual(cpu._reclaimable(dict(active_file=40, inactive_file=10, file_dirty=60)), 0)
        self.assertEqual(
            cpu._reclaimable(
                dict(active_file=80, inactive_file=12, file_mapped=60, file_writeback=4)
            ),
            14,
        )
        from unittest.mock import Mock

        encoder = Mock()
        encoder.id_to_token.side_effect = lambda t: {1: "end", 2: "other"}.get(t)
        self.assertEqual(cpu._stops({"eos_token_id": [1, 2]}, 1, encoder), [1, 2])
        for bad in ([2], [1, 1], [1, 3], True):
            with self.assertRaisesRegex(ValueError, "invalid generation"):
                cpu._stops({"eos_token_id": bad}, 1, encoder)

    def test_bad_labels_or_staging_into_a_model_cannot_run(self):
        with self.assertRaises(ValueError):
            self.app.run(self.src, self.dst, self.src / "x", threads=1)
        with self.assertRaisesRegex(ValueError, "quality labels"):
            self.app.run(self.src, self.dst, self.out, threads=1, labels=self.app.dataset.DATA)
