"""Verify that independent arrival profiles guide one draw without becoming GP labels."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from switch_arrival_guidance_fixtures import build, collect
from switch_arrival_path_cases import audit, batch, bind, digest


PIN = "arrival_guidance_sha256"


def _entry(job, root, source):
    return dict(
        step=len(job["history"]),
        instrumented=job["instrumented"],
        site=job["site"],
        root=root,
        model_source=source,
    )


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
