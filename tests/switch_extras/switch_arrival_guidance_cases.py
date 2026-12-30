"""Verify that independent arrival profiles guide one draw without becoming GP labels."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from switch_arrival_guidance_fixtures import build, collect
from switch_arrival_path_cases import audit, batch, bind, digest
import switch_arrival_pipeline_cases as pipeline
import switch_arrival_site_fixtures as gates


PIN = "arrival_guidance_sha256"


def _entry(job, root, source):
    return dict(
        step=len(job["history"]),
        instrumented=job["instrumented"],
        site=job["site"],
        root=root,
        model_source=source,
    )


def _redistribute(job, j, arm, hits):
    """Keep 50% aggregate hits in the short class, including the first mixed step."""
    for doc in (job["screen"], job["instrumented"]):
        wrapper = dict(instrumented=doc)
        b = batch(wrapper, j, arm)
        for row, count in zip(b["requests"][1], hits):
            row["cached_tokens"] = count
        ranks = b["arrival_steps"]["ranks"]
        for rank in ranks:
            rank["steps"][0]["slots"][1][1] = 512 - hits[0]
            rank["steps"][3]["slots"][0][1] = 512 - hits[1]
            rank["inputs_sha256"] = audit.steps.inputs(b["requests"], range(5))
        bind(wrapper, j, arm)


class ArrivalCacheContrast(unittest.TestCase):
    def test_explicit_cache_toggle_preserves_a_passing_timed_comparison(self):
        setup, capture = pipeline.ArrivalPipeline.setUp, pipeline.ArrivalPipeline.capture

        def toggle_only(run):
            setup(run)
            f = run.f
            f.case["baseline"]["prefill_chunk"] = 2048
            f.case["space"] = {k: [v] for k, v in f.case["baseline"].items()}
            f.case["space"]["prefix_cache"] = [0, 1]
            f.policy["case_sha256"] = digest(f.case)
            f.space = audit.switch_space.enumerate_space(f.case)
            run.request = f.plan()["decision"]["request"]

        def timed(run, case, cfg, *args):
            groups = capture(run, case, cfg, *args)
            for group in groups:
                for row in group:
                    if cfg["prefix_cache"]:
                        row.update(first_ms=3.1, last_ms=5.1, end_ms=6)
                    else:
                        row["cached_tokens"] = 0
            if not cfg["prefix_cache"]:
                for rank in run.proofs[-1]["arrival_steps"]["ranks"]:
                    rank["inputs_sha256"] = audit.steps.inputs(groups, range(5))
                    for step in rank["steps"]:
                        for slot in step["slots"]:
                            slot[1] *= 2
            return groups

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            with (
                patch.object(pipeline.ArrivalPipeline, "setUp", toggle_only),
                patch.object(pipeline.ArrivalPipeline, "capture", timed),
            ):
                job, source, _ = gates.build(self, root)
            result = audit.replay(job, root, model_source=source)
            self.assertTrue(result["timing_screen_pass"])
            self.assertEqual(result["cache_alignment"]["reason"], "prefix_cache_contrast")
            self.assertEqual(result["cache_alignment"]["witness_mismatches"], 3)
            self.assertFalse(result["change"]["review_axes"])
            self.assertFalse(result["site_review"]["generation_screen_pass"])

    def test_unmatched_cache_suppresses_generation_even_with_matched_gate_work(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            job, source, catalog = gates.build(self, root)
            original = audit.replay(job, root, model_source=source)
            self.assertTrue(original["site_review"]["generation_screen_pass"])
            _redistribute(job, 2, "control", (128, 384))
            output = root / "operator"
            result = audit.replay(
                job, root, model_source=source, catalog=catalog, operator_out=output
            )
            self.assertEqual(
                result["site_review"]["blockers"], {"cache": ["cache_distribution_changed"]}
            )
            self.assertFalse(result["site_review"]["generation_screen_pass"])
            self.assertFalse(output.exists())


class ArrivalGuidance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.helper = unittest.TestCase()
        cls.addClassCleanup(cls.helper.doCleanups)
        cls.job, cls.source, _ = build(cls.helper, cls.root)
        cls.guidance = _entry(cls.job, cls.root, cls.source)
        cls.history = [*cls.job["history"], cls.job["screen"]]
        cls.f = cls.helper._arrival_guidance_run.f
        # Numerical predictions only. Every invocation must recheck the
        # entire prefix, CSVs, source and selected request.
        cls.forecasts = audit.rank.ForecastReplay()
        cls.base = cls.plan()

    @classmethod
    def plan(cls, history=None, **options):
        f = cls.f
        return audit.rank.plan(
            f.case,
            f.space,
            f.profile,
            f.policy,
            cls.history if history is None else history,
            root=f.root,
            _forecasts=cls.forecasts,
            **options,
        )

    def test_equal_hit_rates_cannot_hide_swapped_requests_or_cancel_between_rounds(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                job = deepcopy(self.job)
                left, right = (128, 384), (384, 128)
                _redistribute(job, 1, "control", left)
                _redistribute(job, 1, "treatment", right)
                if reverse:
                    _redistribute(job, 2, "control", right)
                    _redistribute(job, 2, "treatment", left)
                history = [*job["history"], job["screen"]]
                base = self.plan(history)
                g = _entry(job, self.root, self.source)
                guided = self.plan(history, arrival_guidance=[g])
                step, previous = guided["decision"], base["decision"]
                self.assertEqual(step["request"]["candidate"], previous["request"]["candidate"])
                self.assertEqual(guided["observations"], base["observations"])
                self.assertEqual(step["lookahead_graph"], previous["lookahead_graph"])
                self.assertEqual(
                    [(r["candidate"], r["two"]) for r in step["ranking"]],
                    [(r["candidate"], r["two"]) for r in previous["ranking"]],
                )
                detail = step["arrival_guidance"]
                self.assertFalse(detail["repeated_shift"] or detail["axes"])
                self.assertEqual(detail["status"], "cache_distribution_changed")
                self.assertEqual(detail["cache_alignment"]["redistributed_rounds"], 1 + reverse)
                self.assertEqual(detail["cache_alignment"]["request_mismatches"], 2 + 2 * reverse)
                self.assertIn(PIN, step["request"])

    def test_warmup_and_matched_round_variation_do_not_block_guidance(self):
        job = deepcopy(self.job)
        _redistribute(job, 0, "treatment", (128, 384))
        for arm in ("control", "treatment"):
            _redistribute(job, 1, arm, (384, 128))
        g = _entry(job, self.root, self.source)
        history = [*job["history"], job["screen"]]
        step = self.plan(history, arrival_guidance=[g])["decision"]
        self.assertEqual(step["arrival_guidance"]["status"], "prioritized")
        self.assertEqual(step["arrival_guidance"]["original_rank"], 8)

    def test_graph_only_neighbor_keeps_gp_scores_and_expires_after_one_draw(self):
        original = self.base["decision"]
        self.assertEqual(original["method"], "two")
        self.assertTrue(original["full_lookahead"])
        self.assertEqual(original["lookahead_graph"]["directed_edges"], 29 * 28)
        self.assertNotIn(PIN, original["request"])
        previous = self.job["request"]["treatment"]
        target = dict(previous, graph=1 - previous["graph"])
        self.assertEqual(original["ranking"][7]["settings"], target)
        options = dict(arrival_guidance=[self.guidance])
        report = {}
        guided = self.plan(_decision_audit=report, **options)
        step = guided["decision"]
        self.assertEqual(guided["observations"], self.base["observations"])
        self.assertEqual(guided["requests"], self.base["requests"])
        self.assertEqual(step["lookahead_graph"], original["lookahead_graph"])
        self.assertEqual(step["method"], "two")
        self.assertEqual(step["arrival_guidance"]["status"], "prioritized")
        request = step["request"]
        self.assertEqual(request["treatment"], target)
        self.assertEqual(request["candidate"], digest(target))
        self.assertEqual(step["ranking"][0]["candidate"], request["candidate"])
        self.assertRegex(request[PIN], "^[0-9a-f]{64}$")
        self.assertEqual(report["metric"], "arrival_design_score")
        self.assertEqual(report["lookahead_graph"], original["lookahead_graph"])
        self.assertEqual(report["shortlist_comparison"]["metric"], report["metric"])
        winner = report["runs"][0]
        self.assertEqual(winner["choice"], request["candidate"])
        self.assertEqual(winner["value"], step["ranking"][0]["arrival_design_score"])
        self.assertEqual(winner["two_step_probability"], original["ranking"][7]["two"])
        for field in ("one", "two", "predicted_margins"):
            self.assertEqual(
                {r["candidate"]: r[field] for r in original["ranking"]},
                {r["candidate"]: r[field] for r in step["ranking"]},
            )
        receipt = collect(
            self.helper,
            self.job,
            request,
            history=self.history,
            _forecasts=self.forecasts,
            **options,
        )
        self.assertEqual(receipt["request_sha256"], digest(request))
        extended = [*self.history, receipt]
        after = self.plan(extended, **options)
        self.assertEqual(after["requests"][-1], request)
        self.assertEqual(len(after["observations"]), 3)
        self.assertEqual(after["decision"]["action"], "screen")
        self.assertNotIn(PIN, after["decision"]["request"])
        with self.assertRaises(ValueError):
            self.plan(extended)

        # Even a later, correctly selected trial cannot reuse a profiling
        # activation. Recompute the trace and order pins to isolate this gate.
        altered = deepcopy(receipt)
        wrapper = dict(instrumented=altered)
        batch(wrapper)["rank_proofs"]["0"] = batch(self.job)["rank_proofs"]["0"]
        bind(wrapper)
        with self.assertRaises(ValueError):
            self.plan([*self.history, altered], **options)

    def test_no_topology_neighbor_preserves_the_draw_but_still_binds_the_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job, source, _ = build(self, root, mode="communication")
            f = self._arrival_guidance_run.f
            history = [*job["history"], job["screen"]]
            opts = dict(arrival_guidance=[_entry(job, root, source)])
            original = audit.rank.plan(
                f.case,
                f.space,
                f.profile,
                f.policy,
                history,
                root=f.root,
                _forecasts=self.forecasts,
            )["decision"]
            guided = audit.rank.plan(
                f.case,
                f.space,
                f.profile,
                f.policy,
                history,
                root=f.root,
                _forecasts=self.forecasts,
                **opts,
            )["decision"]
            self.assertEqual(guided["arrival_guidance"]["status"], "no_isolated_candidate")
            self.assertEqual(guided["request"]["candidate"], original["request"]["candidate"])
            self.assertRegex(guided["request"][PIN], "^[0-9a-f]{64}$")
            for request, options in ((original["request"], opts), (guided["request"], {})):
                with self.assertRaises(ValueError):
                    collect(
                        self, job, request, history=history, _forecasts=self.forecasts, **options
                    )
                self.assertFalse(self._arrival_guidance_run.proofs)

    def test_step_is_unique_an_integer_and_bound_to_a_completed_screen(self):
        g = self.guidance
        bad = [[dict(g, step=i)] for i in (True, -1, 0, len(self.history))]
        bad.extend(([g, g], [dict(g, status="prioritized")], [dict(g, axes=["graph"])]))
        for n, value in enumerate(bad):
            with self.subTest(case=n), self.assertRaises(ValueError):
                self.plan(arrival_guidance=value)

    def test_local_source_and_csv_are_rechecked(self):
        with self.assertRaises(ValueError):
            self.plan(arrival_guidance=[dict(self.guidance, model_source=Path(__file__))])
        # Copy the independent activation files, changing only one byte stream
        # in the excluded warmup. Its declared hash remains unchanged.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in self.root.glob("*.csv"):
                (root / path.name).write_bytes(path.read_bytes())
            entry = batch(self.job, 0)["arrival_path"]["files"][0]
            with (root / entry["path"]).open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaises(ValueError):
                self.plan(arrival_guidance=[dict(self.guidance, root=root)])

    def test_profile_cannot_reuse_proof_from_an_earlier_screen(self):
        altered = deepcopy(self.job)
        prior = batch(dict(instrumented=altered["history"][0]), 0)
        batch(altered)["rank_proofs"]["2"] = prior["rank_proofs"]["0"]
        bind(altered)
        with self.assertRaises(ValueError):
            self.plan(arrival_guidance=[_entry(altered, self.root, self.source)])


if __name__ == "__main__":
    unittest.main()
