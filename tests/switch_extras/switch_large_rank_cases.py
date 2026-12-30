"""Replay fixture CSVs and stream rows through the actual offline joint planner."""

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_joint_cases as fx
import switch_transition_cases as gate

with patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path]):
    import switch_large_rank as large

digest = fx.digest
COMPUTE = fx.joint.EXAMPLES / "compute"
COMM = fx.joint.EXAMPLES / "communication"
EVENTS = fx.joint.switch_attribution.DEMO
MODEL = fx.joint.DEMO / "modeling.py"


class LargeRank(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(fx.ROOT / "scripts"))
        self.addCleanup(sys.path.pop, 0)
        self.gate = gate.TransitionTests()
        self.gate.setUp()
        self.addCleanup(self.gate.doCleanups)
        self.case = self.gate.case
        self.entry = self.gate.route()

    def test_compute_fixture_matches_joint_configuration_ranking(self):
        job = large.rank(self.case, self.entry, COMPUTE, events=EVENTS, model=MODEL)
        self.assertEqual((job["dominant"], job["action"]), ("compute", "screen"))
        self.assertEqual(job["profile_binding"], "standalone")
        self.assertTrue(job["diagnostic_only"] and job["synthetic_trace"])
        self.assertTrue(job["opportunity"]["known"])
        self.assertNotIn("operator_sha256", job["next_request"]["treatment"])
        self.assertFalse(job["operator_change_authorized"] or job["device_requested"])
        self.assertFalse(job["performance_evidence"] or job["deployment_permitted"])
        trace = fx.joint.trace(COMPUTE, 4, self.case["baseline"])
        profile = fx.joint._attributed_after(trace, EVENTS, MODEL)
        expected = fx.rank.plan(
            self.case, fx.switch_space.enumerate_space(self.case), profile, job["policy"]
        )
        self.assertEqual(job["next_request"], expected["decision"]["request"])
        self.assertEqual(job["result_sha256"], digest(expected))
        repeat = large.rank(
            self.case, self.entry, COMPUTE, events=EVENTS, model=MODEL, policy=job["policy"]
        )
        self.assertEqual(digest(repeat), digest(json.loads(json.dumps(job))))
        with self.assertRaises(ValueError):
            large.rank(self.case, self.entry, COMPUTE, policy=job["policy"])

    def test_transition_first_without_accessing_an_unreviewed_capture(self):
        stop = self.gate.route(self.gate.record)
        for invalid in (
            stop,
            dict(self.entry, case_sha256=digest("another")),
            dict(self.entry, integration_gaps=["unreviewed"]),
            dict(self.entry, operator_change_authorized=True),
            dict(self.entry, target_sha256=digest("wrong target")),
            dict(self.entry, admission_sha256=None),
        ):
            with self.assertRaisesRegex(ValueError, "admitted transition"):
                large.rank(self.case, invalid, self.gate.target.parent / "does-not-exist")

    def test_operator_generation_uses_real_graph_and_never_arms_a_patch(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "op"
            job = dict(out=out, catalog=fx.joint.DEMO / "catalog.json")

            def propose(trace, **inputs):
                return large.rank(self.case, self.entry, trace, operator_review=job, **inputs)

            comm = propose(COMM)
            self.assertEqual(comm["operator_review"]["action"], "keep_joint_decision")
            unknown = propose(COMPUTE)
            self.assertEqual(
                unknown["operator_review"]["action"], "require_critical_path_and_source_map"
            )
            self.assertFalse(out.exists())
            batch = propose(COMPUTE, events=EVENTS, model=MODEL)
            proposal = batch["operator_review"]
            self.assertEqual(proposal["action"], "review_patch_binding")
            self.assertTrue(proposal["synthetic"])
            self.assertTrue(proposal["oracle"]["rollback"])
            self.assertTrue(proposal["oracle"]["intentional_corruption_rejected"])
            self.assertFalse(
                proposal["deployment_permitted"] or batch["operator_change_authorized"]
            )
            self.assertNotIn("operator_sha256", batch["next_request"]["treatment"])
            self.assertTrue((out / "operator-0").is_dir())
            self.assertFalse((out / "delivery").exists())
            with self.assertRaises(FileExistsError):
                propose(COMPUTE, events=EVENTS, model=MODEL)

    def test_no_service_patch_or_foreign_receipt(self):
        policy = fx.joint.defaults(self.case, fx.joint.trace(COMPUTE, 4, self.case["baseline"]))
        for changes in (
            dict(scope="service"),
            dict(approved_patch_sha256=digest("patch")),
            dict(operator_sha256=digest("operator")),
            dict(transition_sha256=digest("other transition")),
            dict(weights_sha256=digest("unverified")),
            dict(profile_sha256=digest("another profile")),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                large.rank(self.case, self.entry, COMPUTE, policy=dict(policy, **changes))
        with self.assertRaises(ValueError):
            large.rank(self.case, self.entry, COMPUTE, receipts=[dict(scope="service")])
        with self.assertRaises(ValueError):
            large.rank(self.case, self.entry, COMPUTE, after=COMM)

    def test_local_paths_and_nested_source_only(self):
        remote = "//not-a-host.invalid/share"
        with patch.object(large, "_ordinary", side_effect=AssertionError("unexpected path access")):
            with self.assertRaisesRegex(ValueError, "local path"):
                large.rank(self.case, self.entry, remote)
        for key in ("events", "model"):
            with self.assertRaisesRegex(ValueError, "local path"):
                large.rank(self.case, self.entry, COMPUTE, **{key: remote})
        doc = fx.joint.load(EVENTS)
        doc["sources"][0]["path"] = remote
        path = self.gate.target.parent / "events.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "local relative"):
            large.rank(self.case, self.entry, COMPUTE, events=path)

    def test_replay_one_real_ranked_request_and_pair_a_second_fixture_trace(self):
        lab = fx.Decisions()
        lab.setUp()
        self.addCleanup(lab.doCleanups)
        self.case.pop("baseline_goals")
        self.case["workloads"] = lab.case["workloads"]
        entry = self.gate.route()
        policy = dict(lab.policy, case_sha256=digest(self.case))
        first = large.rank(self.case, entry, COMM, policy=policy)
        self.assertNotIn("transition_sha256", policy)
        req = first["next_request"]
        later = fx.joint.trace(COMPUTE, 4, req["treatment"])
        row = dict(lab.simulate(req), after_profile_sha256=later["evidence_sha256"])

        def replay(raw):
            return large.rank(
                self.case, entry, COMM, policy=first["policy"], receipts=[raw], after=COMPUTE
            )

        result = replay(row)
        self.assertEqual(result["requests"], [req])
        self.assertEqual(result["remaining"], policy["budget"] - 1)
        self.assertEqual(result["after"]["current"], "compute")
        self.assertFalse(result["after"]["causal_gain_proven"])
        self.assertTrue(result["observations"][0]["screening_pass"])
        self.assertEqual(result["next_request"]["step"], 1)
        with self.assertRaisesRegex(ValueError, "unbound after"):
            replay(dict(row, after_profile_sha256=digest("not bound")))
        with self.assertRaisesRegex(ValueError, "unscheduled"):
            replay(dict(row, request_sha256=digest("foreign")))

    def test_export_capture_runtime_and_treatment_are_bound(self):
        root = self.gate.source.parent / "capture"

        def step(run, phase, index):
            return [
                dict(
                    run_id=run,
                    rank=r,
                    device=0,
                    phase=phase,
                    step=index,
                    tokens=16,
                    start_ns=index * 10000 + r * 100000,
                    end_ns=(index + 1) * 10000 + r * 100000,
                )
                for r in range(4)
            ]

        @contextmanager
        def capture(raw, run, count):
            yield
            for r in range(count):
                path = raw / f"rank-{r}"
                path.mkdir()
                lines = ["Device,Name,Type,Start(ns),End(ns),synthetic"]
                for i in range(1, 4):
                    start = i * 10000 + r * 100000
                    lines.append(f"0,MatMul,AI_CORE,{start},{start + 8000},true")
                (path / "kernel_details.csv").write_text("\n".join(lines))

        runtime = digest("local-runtime")
        large.switch_reprofile.collect(
            root,
            run_id="offline",
            identity_sha256=runtime,
            treatment_sha256=digest(self.case["baseline"]),
            expected_ranks=4,
            step=step,
            capture=capture,
            warmup=1,
            prefill=1,
            decode=2,
        )
        job = large.rank(self.case, self.entry, root)
        self.assertEqual(job["profile_binding"], "capture")
        self.assertEqual(job["policy"]["runtime_sha256"], runtime)
        self.assertTrue(job["diagnostic_only"])
        with self.assertRaises(ValueError):
            large.rank(
                self.case,
                self.entry,
                root,
                policy=dict(job["policy"], runtime_sha256=digest("old")),
            )
        self.case["baseline"]["prefill_chunk"] = 512
        with self.assertRaisesRegex(ValueError, "different capture treatment"):
            large.rank(self.case, self.gate.route(), root)


if __name__ == "__main__":
    unittest.main()
