"""State transitions with an isolated replayer. Real journal checks live in link_cases."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(
    sys,
    "path",
    [str(Path(__file__).resolve().parents[2] / "scripts"), str(Path(__file__).parent), *sys.path],
):
    import switch_concurrent_gate as gate
    import switch_concurrent_link as link
    import switch_cycle_engine_cases as owner
    import switch_cycle_quality as quality
    import switch_large_feedback as feedback
    import switch_large_evidence as evidence
    import switch_rank_runtime as backend
    from switch_trial import digest

cycle = owner.cycle


class Integrated(unittest.TestCase):
    def setUp(self):
        sim = self.sim = owner.FinalDispatch()
        sim.setUp()
        self.addCleanup(sim.doCleanups)
        lab = self.lab = sim.lab
        lab.require_concurrent()
        self.plan = lab.fx.plan
        self.manifest = dict(n=4, clock_sha256=digest("boot"), leases=[dict(end_ns=200)])
        self.task = digest(self.manifest)
        self.obs = dict(
            task_sha256=self.task,
            clock_sha256=digest("boot"),
            released_ns=200,
            proofs=[digest("fixed")],
        )
        self.proof = dict(head_sha256=digest("service-head"))
        self.passes = []
        self.started = []
        self.panel = self.service("passed")
        self.contract = dict(model="test")
        self.authorizations = []
        self.recorded = []

        def measures(plan, receipts, accounting):
            result = lab.measurements(plan, receipts, accounting)
            if result["passed"]:
                result.update(observation=self.obs.copy(), checks=[], reasons=[])
            return result

        def account(plan, price, limit_ns, *, task_manifest, task_sha256, **kw):
            if task_manifest.get("n") == 4:
                self.assertEqual(task_manifest, self.manifest)
                self.assertEqual(task_sha256, self.task)
                task_manifest, task_sha256 = dict(n=4), digest(dict(n=4))
            return lab.account(
                plan, price, limit_ns, task_manifest=task_manifest, task_sha256=task_sha256, **kw
            )

        def settle(request):
            row = lab.settle(request)
            if row["task_manifest"]["n"] == 4:
                row.update(task_manifest=self.manifest, task_sha256=self.task)
            return row

        sim.settle = settle

        def advance(result, *, write):
            self.assertEqual(result["completed_sections"], 4)
            self.assertEqual(result["evidence"]["accounting"]["task_sha256"], self.task)
            self.started.append(write)
            return deepcopy(self.proof)

        sim.advance_concurrent = advance

        def verify(plan, manifest, proof):
            self.assertEqual(manifest, self.manifest)
            self.assertEqual(proof, self.proof)
            return deepcopy(self.panel)

        def authorize(req):
            self.authorizations.append(req)
            return owner.FinalDispatch.authorize(sim, req)

        def history(root, inputs, path):
            doc = cycle.joint.load(path)
            self.recorded.append(doc)
            return dict(
                action="review_quality", feedback=dict(review_candidate=False), withheld_configs=[]
            )

        self.fx = [
            patch.object(cycle.fixed.budget, "account", side_effect=account),
            patch.object(evidence.metrics, "assess", side_effect=measures),
            patch.object(link, "verify", side_effect=verify),
            patch.object(backend, "make_factory", return_value=lab.fx.factory),
            patch.object(cycle, "_history", side_effect=history),
        ]
        for change in self.fx:
            change.start()
            self.addCleanup(change.stop)
        self.sim.authorize = authorize

    def service(self, status, reasons=()):
        return dict(
            status=status,
            task_sha256=self.task,
            settled_card_ns=44,
            failure="comparison_failed" if status == "failed" else None,
            end_ns=300,
            proofs=[digest("service")],
            report_sha256=digest("replayed"),
            head_sha256=self.proof["head_sha256"],
            comparisons=[
                dict(
                    control="new_native",
                    concurrency=5,
                    comparison=dict(reasons=list(reasons), candidate_over_control={}),
                )
            ],
        )

    def finish(self, **changes):
        sim = self.sim
        return cycle._finish(
            sim.root, sim.root, sim.job, sim.job, sim, {}, {"max_sections": 4, **changes}
        )

    def test_partial_to_full_then_replay_no_new_service_lease(self):
        def public(result, initial, base, *, write):
            obs = result["performance"]["observation"]
            self.assertEqual(obs["concurrent_sha256"], digest(self.panel))
            self.assertEqual(set(obs["proofs"]), {digest("service"), digest("fixed")})
            self.assertEqual((obs["fixed_released_ns"], obs["released_ns"]), (200, 300))
            self.passes.append(write)
            return dict(veto=False, public_quality_pass=True)

        self.sim.public_quality = public
        self.panel = self.service("pending")
        partial = self.finish()
        self.assertEqual(partial["action"], "need_concurrent")
        self.assertEqual(self.passes, [])
        self.assertFalse(self.recorded)
        self.proof["head_sha256"] = digest("final")
        self.panel = self.service("passed")
        result = self.finish(expected_sha256=partial["fixed_sha256"])
        self.assertEqual(result["action"], "review_public_candidate")
        self.assertEqual(result["business_quality"], "pending")
        self.assertNotEqual(partial["fixed_sha256"], result["fixed_sha256"])
        self.assertEqual(self.recorded[0]["concurrent_proof"], self.proof)
        self.assertEqual(
            self.finish(max_sections=0, expected_sha256=result["fixed_sha256"]), result
        )
        self.assertEqual(self.started, [True, True, False])
        self.assertEqual(self.passes, [True, False])
        self.assertEqual(len(self.lab.settlements), 4)
        self.panel["settled_card_ns"] += 1
        with self.assertRaisesRegex(ValueError, "different service replay"):
            self.finish(max_sections=0)
        self.proof["head_sha256"] = digest("other")
        with self.assertRaisesRegex(ValueError, "different service head"):
            self.finish()
        self.assertEqual(self.passes, [True, False])

    def test_business_quality_only_after_settlement_and_fresh_authorization(self):
        def collect(plan, obs, request, *, activate=None):
            gate.check_quality(plan, obs)
            if activate is None:
                return dict(quality=dict(status="missing", reason="missing_engine"))
            self.assertEqual(self.authorizations[-1]["concurrent_sha256"], digest(self.panel))
            self.passes.append(1)
            return dict(evidence=dict(paths={}, contract_sha256=digest(self.contract)))

        with (
            patch.object(quality, "freeze", return_value=self.contract),
            patch.object(quality, "collect", side_effect=collect),
            patch.object(
                quality.large,
                "assess",
                return_value=dict(status="inconclusive", veto=False, passed=False),
            ),
        ):
            first = self.finish(quality_request=dict(spec={}), quality_activate=self.fail)
            self.assertEqual(first["action"], "review_quality")
            self.assertEqual(self.started, [True, False])
            self.finish(max_sections=0, expected_sha256=first["fixed_sha256"])
        self.assertEqual(self.passes, [1])
        self.assertEqual(self.sim.grants, ["open_register", *(["fixed"] * 4), "quality"])

    def test_failed_service_is_not_a_quality_grant(self):
        self.panel = self.service("failed", ["regression.requests_per_s"])
        self.sim.public_quality = self.fail
        with patch.object(cycle.fixed, "_quality", side_effect=self.fail):
            result = self.finish()
            self.assertEqual(result["action"], "concurrent_veto")
            self.assertEqual(self.recorded[0]["concurrent_proof"], self.proof)
            self.assertEqual(self.finish(max_sections=0), result)
        self.assertEqual(self.started, [True, False])

    def test_fixed_only_and_wrong_timeline_cannot_unlock_quality(self):
        with self.assertRaisesRegex(ValueError, "need_concurrent"):
            gate.check_quality(self.plan, self.obs)
        self.panel["proofs"] = list(self.obs["proofs"])
        with self.assertRaisesRegex(ValueError, "reused service"):
            self.finish()
        self.panel = self.service("passed")
        self.panel["end_ns"] = 200
        with self.assertRaisesRegex(ValueError, "concurrent task or time"):
            self.finish()
        self.assertFalse(self.recorded)

    def test_existing_tail_without_renewed_host_binding_is_read_only(self):
        result = self.finish()
        self.sim.advance_concurrent = lambda result, *, write: None
        with self.assertRaisesRegex(ValueError, "different service head"):
            self.finish()
        del self.sim.advance_concurrent
        with self.assertRaisesRegex(ValueError, "different service head"):
            self.finish()
        self.assertEqual(self.finish(max_sections=0), result)

    def test_external_replay_rederives_the_quality_clock_before_freezing(self):
        doc = dict(
            arms=self.plan["arms"],
            receipts=[{}] * 4,
            accounting=dict(
                task_manifest=self.manifest, task_sha256=self.task, ledger=[digest({})] * 4
            ),
            concurrent_proof=self.proof,
            freeze_quality=dict(spec={}, paths={}),
        )
        entry = dict(action="profile_and_tune", identity_scope="pinned_files", checkpoints={})

        def replay():
            return evidence.evaluate(doc, {}, {}, entry, {}, dict(new={}, old={}))

        with (
            patch.object(evidence, "_plan", return_value=self.plan),
            patch.object(evidence.quality, "freeze", return_value=self.contract) as freeze,
        ):
            result = replay()
            self.assertEqual(freeze.call_args.args[1]["concurrent_sha256"], digest(self.panel))
            self.assertEqual(freeze.call_args.args[1]["released_ns"], 300)
            self.assertEqual(result["concurrent_link"]["proof"], self.proof)
            self.panel = self.service("pending")
            with self.assertRaisesRegex(ValueError, "partial service"):
                replay()
            self.panel = self.service("failed")
            with self.assertRaisesRegex(ValueError, "need_concurrent"):
                replay()
            del doc["concurrent_proof"]
            with self.assertRaisesRegex(ValueError, "need_concurrent"):
                replay()
            self.assertEqual(freeze.call_count, 1)

    def test_feedback_rechecks_proof_and_distinguishes_unstable_controls(self):
        def replay():
            result = dict(
                plan=self.plan,
                performance=dict(
                    observation=deepcopy(self.obs),
                    passed=True,
                    veto=False,
                    checks=[],
                    reasons=[],
                    status="passed",
                ),
                quality=dict(status="passed", passed=True, veto=False),
                action="review_engine_candidate",
                search=dict(candidates=[]),
                ranking=None,
            )
            accounting = dict(task_manifest=self.manifest, task_sha256=self.task)
            gate.bind(result, accounting, self.proof)
            result.update(concurrent_link=dict(manifest=self.manifest, proof=self.proof))
            return result

        first = replay()
        ok = feedback._decision(first, [])
        self.assertTrue(ok["feedback"]["review_candidate"])
        self.assertEqual(ok["feedback"]["concurrent_card_ns"], 44)
        first["concurrent"]["settled_card_ns"] = 0
        with self.assertRaisesRegex(ValueError, "service history"):
            feedback._decision(first, [])
        del first["concurrent_link"]
        with self.assertRaisesRegex(ValueError, "unbound concurrent verdict"):
            feedback._decision(first, [])
        self.panel = self.service(
            "failed", ["control.unstable.ttft_p95_ms", "regression.ttft_p95_ms"]
        )
        unstable = feedback._decision(replay(), [])
        self.assertFalse(unstable["feedback"]["review_candidate"] or unstable["feedback"]["veto"])
        self.assertEqual(unstable["action"], "review_concurrent")
        self.panel = self.service("failed", ["pooled_regression.requests_per_s"])
        negative = feedback._decision(replay(), [ok["feedback"]])
        self.assertEqual(negative["action"], "concurrent_veto")
        self.assertTrue(negative["feedback"]["veto"])
        self.assertEqual(negative["previous_positive_configs"], [])
        self.assertEqual(negative["withheld_configs"], [ok["feedback"]["config_sha256"]])
