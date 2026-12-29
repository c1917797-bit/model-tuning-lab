"""Close and replay synthetic last-pass reviews with the real four-width workload."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_rewrite_task_cases as tasks
import switch_screen_prefix_cases as funding
from switch_rewrite_profile_series_cases import joint, save, series

digest, budget = tasks.digest, tasks.budget
load = tasks.paid.q._load
FIELD = "diagnostic_review_sha256"
SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")


class DiagnosticReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = patch.object(sys, "path", [SCRIPTS, *sys.path])
        paths.start()
        cls.addClassCleanup(paths.stop)
        fixture = tasks.fx.Separation
        fixture.setUpClass()
        cls.addClassCleanup(fixture.doClassCleanups)

    def setUp(self):
        sample = tasks.fx.Separation()
        sample.setUp()
        self.addCleanup(sample.doCleanups)
        self.args = sample.failed_pass()
        self.args.pop("ledger")
        self.args["plan"] = sample.plan
        self.folder = self.args["diagnostic"]
        self.path = self.folder / series.REVIEW
        self.review = load(self.path)
        self.leases = series.read_bill(self.folder)["leases"]
        self.manifest = self.register()
        self.book = {"entries": [{"plan": sample.plan}]}
        self.allocation = funding.allocation(
            self.book, cap=10**18, diagnostic=self.args["diagnostic_sha256"]
        )
        self.allocation["header"][FIELD] = digest(self.review)

    def register(self):
        return tasks.register(self.args, 10**18, diagnostic=self.leases)

    def screen(self, source=None):
        data = self.allocation if source is None else source
        header = data["header"]
        case = {
            funding.prefix.PIN: digest(header),
            "rewrite_reserves_sha256": digest(self.book),
            "price": {},
        }
        directory = self.folder if header["diagnostic_sha256"] is not None else None
        return funding.prefix.Prefix(case, self.book, 0, data, digest(data), directory, None)

    def test_usage_cli_pins_full_review_and_first_safe_start(self):
        root = self.folder.parent
        target = root / "account.json"
        args = [
            "rewrite",
            "profile-usage",
            str(root / "probe.json"),
            str(self.folder),
            "--reviewed",
            "--out",
            str(target),
        ]
        with redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "closed leases"):
                joint.main(args)
            self.assertFalse(target.exists())
            joint.main([*args, "--leases", str(self.folder / series.BILL)])
        usage = load(target)
        self.assertEqual(usage[FIELD], digest(self.review))
        self.assertEqual(usage["attempt_sha256"], self.args["diagnostic_sha256"])
        self.assertNotEqual(usage[FIELD], self.review["review_sha256"])
        self.assertEqual(self.screen().after, usage["reviewed_ns"] + 1)
        self.assertFalse(usage["performance_evidence"] or usage["retry_authorized"])
        admission = {}
        original = tasks.run(self.args, self.manifest, _admission=admission)
        self.assertEqual(admission["not_before_ns"], self.screen().after)
        self.assertEqual(original["task"]["charged_ns"], self.screen().diagnostic_ns)
        self.assertEqual(original["separation"][FIELD], usage[FIELD])

    def test_changed_review_cannot_reuse_allocation_previous_bill_or_manifest(self):
        old = tasks.run(self.args, self.manifest)
        prefix = self.screen()
        for key, value in (("reviewed_ns", 61), ("review_sha256", digest("review B"))):
            with self.subTest(key=key):
                new = dict(self.review, **{key: value})
                save(self.path, new)
                with self.assertRaisesRegex(ValueError, "diagnostic review"):
                    tasks.run(self.args, self.manifest)
                with self.assertRaisesRegex(ValueError, "diagnostic review"):
                    self.screen()
                with self.assertRaisesRegex(ValueError, "diagnostic review"):
                    tasks.run(self.args, self.register(), previous_account=old)
                data = deepcopy(self.allocation)
                data["header"][FIELD] = digest(new)
                amended = self.screen(data)
                self.assertNotEqual(
                    prefix.snapshot()["prefix_sha256"], amended.snapshot()["prefix_sha256"]
                )
                self.assertEqual(amended.after, new["reviewed_ns"] + 1)
                self.assertEqual(amended.diagnostic_ns, prefix.diagnostic_ns)
                old_state = dict(
                    decision=dict(
                        screen_budget=dict(settlement=prefix.snapshot(), screen_charges_ns=[])
                    ),
                    requests=[],
                )
                self.assertTrue(
                    funding.prefix.final_check(old_state, self.manifest, [], prefix.diagnostic_ns)
                )
                with self.assertRaisesRegex(ValueError, "diagnostic review"):
                    funding.prefix.final_check(old_state, self.register(), [], prefix.diagnostic_ns)

    def test_first_review_can_arrive_once_but_cannot_be_dropped(self):
        saved = self.path.with_name("pending.json")
        self.path.rename(saved)
        first = tasks.run(self.args, self.register())
        self.assertIn("diagnostic_review", first["reasons"])
        self.assertNotIn(FIELD, first["separation"])
        saved.rename(self.path)
        result = tasks.run(self.args, self.manifest, previous_account=first)
        self.assertEqual(result["task"]["incremental_charged_ns"], 0)
        self.assertNotIn("diagnostic_review", result["reasons"])
        self.assertEqual(result["task"]["actual_ns"], first["task"]["actual_ns"])
        self.path.rename(saved)
        with self.assertRaisesRegex(ValueError, "diagnostic review"):
            tasks.run(self.args, self.register(), previous_account=result)

    def test_an_attempt_or_unbound_label_cannot_stand_in_for_the_review(self):
        for v in (None, self.review["review_sha256"], self.args["diagnostic_sha256"]):
            with self.subTest(pin=v):
                with self.assertRaisesRegex(ValueError, "diagnostic review"):
                    tasks.run(self.args, dict(self.manifest, **{FIELD: v}))
                data = deepcopy(self.allocation)
                data["header"][FIELD] = v
                with self.assertRaisesRegex(ValueError, "diagnostic review"):
                    self.screen(data)
        data = deepcopy(self.allocation)
        data["header"]["diagnostic_sha256"] = None
        with self.assertRaisesRegex(ValueError, "diagnostic review"):
            self.screen(data)
        unbound = dict(self.manifest)
        del unbound[FIELD]
        with self.assertRaisesRegex(ValueError, "diagnostic review"):
            tasks.run(self.args, unbound)
        del self.allocation["header"][FIELD]
        with self.assertRaisesRegex(ValueError, "diagnostic review"):
            self.screen()


if __name__ == "__main__":
    unittest.main()
