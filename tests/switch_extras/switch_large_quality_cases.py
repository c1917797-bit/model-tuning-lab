"""Local synthetic rows only. A complete fixture cannot authorize quality or serving."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_quality_cases as fx

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_large_quality as large

digest = fx.digest


def _execution(plan, record, contract):
    raw = fx.execution(plan, record, contract)
    old = deepcopy(raw["arms"]["new_native"])
    old.update(contract["arms"]["old_best"])
    old.pop("devices")
    for k in ("service_sha256", "lease_sha256", "release_sha256", "canary_sha256"):
        old[k] = digest(["old", k])
    old["rank_proofs"] = [digest(["old_rank", i]) for i in range(len(old["rank_proofs"]))]
    old["start_ns"] += 400
    old["end_ns"] += 400
    for ds, runs in old["datasets"].items():
        for r in runs:
            r["run_sha256"] = digest(["old", ds, r["round"]])
    raw["arms"]["old_best"] = old
    return raw


class LargeQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        cls.addClassCleanup(sys.path.pop, 0)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.plan, chain, ledger = fx.fx.build(root, regression=False)
        _, cls.record = fx.fx.history.observe(
            cls.plan, *chain[2:], prior=chain[0], prior_coverage=chain[1], accounting=ledger
        )
        cls.spec, cls.paths = fx.inputs(root)
        contract = large.freeze(cls.plan, cls.record, cls.spec, cls.paths)
        cls.evidence = dict(
            contract=contract,
            contract_sha256=digest(contract),
            paths=cls.paths,
            execution=_execution(cls.plan, cls.record, contract),
        )

    def score(self, evidence):
        return large.assess(self.plan, self.record, evidence)

    def test_quality_must_follow_service_and_cannot_reuse_a_service_lease(self):
        import switch_rewrite_preflight as prep

        plan = deepcopy(self.plan)
        p = plan.pop("preflight")
        p["profiles"]["new"]["concurrent_validation"] = dict(
            aliases={name: digest(["test", name]) for name in plan["arms"]},
            session_s=30,
            cleanup_s=5,
            timeout_s=2,
        )
        plan["preflight"] = prep._build(plan, p["profiles"], p["tokens"], p["manifests"])
        fixed = dict(self.record, plan_sha256=digest(plan))
        with self.assertRaisesRegex(ValueError, "need_concurrent"):
            large.freeze(plan, fixed, self.spec, self.paths)
        obs = dict(
            fixed,
            concurrent_sha256=digest("fixture service"),
            fixed_released_ns=fixed["released_ns"],
            released_ns=fixed["released_ns"] + 1000,
            proofs=[*fixed["proofs"], large.fingerprint(digest("service lease"))],
        )
        contract = large.freeze(plan, obs, self.spec, self.paths)
        row = dict(
            contract=contract,
            contract_sha256=digest(contract),
            paths=self.paths,
            execution=_execution(plan, obs, contract),
        )
        result = large.assess(plan, obs, row)
        self.assertEqual(result["status"], "diagnostic_only")
        self.assertFalse(result["passed"])
        with self.assertRaisesRegex(ValueError, "different quality plan"):
            large.assess(plan, dict(obs, concurrent_sha256=digest("different service")), row)
        for change in (
            dict(start_ns=obs["released_ns"]),
            dict(lease_sha256=digest("service lease")),
        ):
            stale = deepcopy(row)
            stale["execution"]["arms"]["new_native"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                large.assess(plan, obs, stale)

    def test_missing_and_synthetic_never_approve_or_veto_production(self):
        report = large.assess(None, None)
        self.assertEqual(report["status"], "missing")
        self.assertFalse(report["passed"] or report["veto"])
        report = self.score(self.evidence)
        self.assertEqual(report["status"], "diagnostic_only")
        for flag in (
            "passed",
            "veto",
            "quality_evidence",
            "service_evidence",
            "deployment_permitted",
        ):
            self.assertFalse(report[flag])
        for control in ("new_native", "old_best"):
            panel = report["comparisons"][control]
            self.assertEqual(panel["verdict"], "regression")
            self.assertEqual(set(panel["datasets"]), {"gsm8k", "longbenchv2", "business"})
            biz = panel["datasets"]["business"]
            self.assertEqual(biz["overall"]["accuracy"]["verdict"], "within_limits")
            critical = biz["categories"][digest("sensitive")]
            self.assertEqual(critical["accuracy"]["losses"], 3)
            self.assertEqual(critical["accuracy"]["verdict"], "regression")
        wire = json.dumps(report)
        for value in ("private-label", "test-sensitive", "regular", str(self.paths["gsm8k"])):
            self.assertNotIn(value, wire)

    def test_only_old_baseline_detects_a_loss(self):
        data = deepcopy(self.evidence)
        arms = data["execution"]["arms"]
        for native, cand in zip(
            arms["new_native"]["datasets"]["business"],
            arms["new_optimized"]["datasets"]["business"],
        ):
            native.update(rows=cand["rows"], raw_sha256=cand["raw_sha256"])
        report = self.score(data)
        checks = report["comparisons"]
        self.assertEqual(report["native_vs_old"]["verdict"], "regression")
        self.assertEqual(checks["new_native"]["verdict"], "within_limits")
        self.assertEqual(checks["old_best"]["verdict"], "regression")

    def test_variation_in_control_requires_review(self):
        data = deepcopy(self.evidence)
        arms = data["execution"]["arms"]
        native = arms["new_native"]["datasets"]["business"][0]
        cand = arms["new_optimized"]["datasets"]["business"][0]
        native.update(rows=cand["rows"], raw_sha256=cand["raw_sha256"])
        self.assertEqual(self.score(data)["comparisons"]["new_native"]["verdict"], "inconclusive")

    def test_rejects_summary_missing_chain_and_cpu(self):
        for plan, record in (
            (dict(self.plan, scope="cpu_diagnostic"), self.record),
            (self.plan, dict(self.record, control="new_native")),
            (self.plan, dict(self.record, receipts=self.record["receipts"][:2])),
            (self.plan, dict(self.record, receipts=self.record["receipts"][:1] * 4)),
            (self.plan, dict(self.record, valid_outputs=False)),
            (self.plan, dict(self.record, plan_sha256=digest("other"))),
        ):
            with self.assertRaises(ValueError):
                large.freeze(plan, record, self.spec, self.paths)
        with self.assertRaises(ValueError):
            self.score(dict(passed=True))
        with self.assertRaises(ValueError):
            large.freeze(
                self.plan, self.record, self.spec, self.paths, sensitive_categories=["gone"]
            )

    def test_rechecks_raw_rows_including_old_and_every_dataset(self):
        for name in large.ARMS:
            for ds in fx.quality.DATASETS:
                data = deepcopy(self.evidence)
                run = data["execution"]["arms"][name]["datasets"][ds][-1]
                row = run["rows"][0]
                row["correct"] = not row["correct"]
                run["raw_sha256"] = digest(run["rows"])
                with self.subTest(name=name, ds=ds), self.assertRaisesRegex(ValueError, "rescore"):
                    self.score(data)

    def test_no_reused_service_or_probe_and_no_changed_profile(self):
        for kind in (
            "clock",
            "lifetime",
            "service",
            "run",
            "rank",
            "receipt",
            "profile",
            "arm",
            "round",
        ):
            data = deepcopy(self.evidence)
            arms = data["execution"]["arms"]
            old, cand = arms["old_best"], arms["new_optimized"]
            if kind == "clock":
                old["clock_sha256"] = digest("another")
            elif kind == "lifetime":
                old["start_ns"] = cand["end_ns"]
            elif kind == "service":
                old["service_sha256"] = cand["service_sha256"]
            elif kind == "run":
                old["datasets"]["gsm8k"][0]["run_sha256"] = cand["datasets"]["business"][0][
                    "run_sha256"
                ]
            elif kind == "rank":
                old["rank_proofs"][0] = old["rank_proofs"][1]
            elif kind == "receipt":
                old["canary_sha256"] = self.record["receipts"][0]
            elif kind == "profile":
                old["settings_sha256"] = digest("wrong settings")
            elif kind == "arm":
                old["arm_sha256"] = cand["arm_sha256"]
            else:
                old["datasets"]["gsm8k"].pop()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.score(data)

    def test_independent_inputs_and_rebuilt_contract(self):
        for key in ("scripts", "arms", "samples"):
            data = deepcopy(self.evidence)
            data["contract"][key].clear()
            data["contract_sha256"] = data["execution"]["contract_sha256"] = digest(
                data["contract"]
            )
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.score(data)
        with self.assertRaises(ValueError):
            self.score(dict(self.evidence, contract_sha256=digest("new-pin")))
        with self.assertRaises(ValueError):
            self.score(dict(self.evidence, paths=dict(self.paths, gsm8k=self.paths["business"])))


if __name__ == "__main__":
    unittest.main()
