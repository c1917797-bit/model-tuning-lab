"""Exercise pinned entry, interrupted retries and settlement with local fixture callbacks."""

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import switch_rewrite_budget_cases as paid

joint, digest = paid.joint, paid.digest


class Entry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = paid.RewriteBudget
        base.setUpClass()
        cls.addClassCleanup(base.doClassCleanups)
        cls.book, cls.plan = base.book, base.plan

    def setUp(self):
        trial = paid.RewriteBudget()
        trial.setUp()
        self.addCleanup(trial.doCleanups)
        f = self.f = trial.f
        header = dict(
            schema=joint.prefix.SCHEMA,
            allocation_sha256=digest("fixture allocation"),
            hardware_sha256=self.plan["arms"]["new_native"]["hardware_sha256"],
            clock_sha256=digest("fixture clock"),
            limit_ns=10**15,
            rewrite_reserves_sha256=digest(self.book),
            diagnostic_sha256=None,
        )
        self.allocation = dict(header=header, leases=[], screen_failures=[])
        f.case[joint.prefix.PIN] = digest(header)
        f.policy["case_sha256"] = digest(f.case)

    def inputs(self):
        return dict(
            root=self.f.root,
            rewrite_reserves=self.book,
            screen_allocation=self.allocation,
            screen_allocation_sha256=digest(self.allocation),
        )

    def put(self, name, data):
        file = self.f.root / name
        file.write_text(json.dumps(data), encoding="utf-8")
        return file

    def test_cli_replays_pinned_prefix_and_rejects_duplicate_fields(self):
        path = self.put("allocation.json", self.allocation)
        out = self.f.root / "output"
        args = [
            "plan",
            str(self.put("case.json", self.f.case)),
            str(joint.EXAMPLES / "communication"),
            "--rewrite-reserves",
            str(self.put("book.json", self.book)),
            "--screen-allocation",
            str(path),
            "--screen-allocation-sha256",
            digest(self.allocation),
        ]
        with redirect_stdout(StringIO()):
            joint.main(args + ["--out", str(out)])
            joint.main(args + ["--replay", str(out)])
        result = joint.load(out / "report.json")
        audit_out = self.f.root / "audit-only"
        shadow = args + ["--screen-cost-audit-bp", "8000"]
        with redirect_stdout(StringIO()):
            joint.main(shadow + ["--out", str(audit_out)])
            joint.main(shadow + ["--replay", str(audit_out)])
        report = joint.load(audit_out / "report.json")
        self.assertEqual(report["next_request"], result["next_request"])
        self.assertEqual(
            (audit_out / "decision.json").read_bytes(), (out / "decision.json").read_bytes()
        )
        self.assertFalse(report["screen_cost_audit"]["enabled"])
        self.assertIsNone(report["screen_cost_audit"]["risk"]["mean_pinball_ns"])
        self.assertEqual(
            result["next_request"][joint.prefix.PREFIX],
            result["screen_budget"]["settlement"]["prefix_sha256"],
        )
        for name in (
            "switch_screen_prefix",
            "switch_screen_risk",
            "switch_screen_reprofile",
            "switch_task_timeline",
            "task_cost",
            "skill_evolution",
            "check_skill_registry",
        ):
            self.assertEqual(result["scripts"][name], joint.script_id(name + ".py"))
        with self.assertRaisesRegex(ValueError, "screen allocation"):
            joint.main(args[:-1] + [digest("other"), "--out", str(self.f.root / "wrong")])
        path.write_text('{"leases":[],' + json.dumps(self.allocation)[1:], encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            joint.main(args + ["--out", str(self.f.root / "duplicates")])

    def test_linked_profile_is_the_only_diagnostic_source(self):
        args = SimpleNamespace(
            screen_allocation=self.put("pins", self.allocation),
            screen_allocation_sha256=digest(self.allocation),
            screen_diagnostic=None,
            profile=self.f.root / "selected",
            model=self.f.root / "source",
        )
        case = dict(self.f.case, rewrite_profile_sha256=digest("selected"))
        kw = joint._screen_options(args, case)
        self.assertEqual((kw["screen_diagnostic"], kw["screen_model"]), (args.profile, args.model))
        args.screen_diagnostic = self.f.root / "other"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            joint._screen_options(args, case)
        kw = joint._screen_options(args, self.f.case)
        self.assertEqual(kw["screen_diagnostic"], args.screen_diagnostic)
        with self.assertRaisesRegex(ValueError, "unbound"):
            joint._screen_options(args, {})

    def request(self):
        f = self.f
        return joint.rank.plan(f.case, f.space, f.profile, f.policy, **self.inputs())["decision"][
            "request"
        ]

    def capture(self, request, activate, folder):
        f = self.f
        return joint.evidence.collect(
            f.case,
            f.policy,
            request,
            f.ref,
            activate,
            Mock(),
            profile=f.profile,
            attempt_dir=folder,
            **self.inputs(),
        )

    def review(self, request):
        self.allocation["screen_failures"].append(
            dict(
                step=request["step"],
                request_sha256=digest(request),
                devices=4,
                start_ns=1,
                end_ns=20,
                reviewed_ns=21,
                review_sha256=digest("approved"),
                reason="interrupted",
                lease_sha256=digest("lease"),
                release_sha256=digest("release"),
                failure_sha256=digest("interruption"),
                sample_proofs=[digest("aborted sample")],
            )
        )

    def test_retry_after_review_has_its_own_exclusive_marker(self):
        first = self.request()
        folder = self.f.root
        activate = Mock(side_effect=RuntimeError("interrupted"))
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.capture(first, activate, folder)
        with self.assertRaises(FileExistsError):
            self.capture(first, activate, folder)
        self.review(first)
        retry = self.request()
        self.assertNotEqual(first[joint.prefix.PREFIX], retry[joint.prefix.PREFIX])
        self.assertEqual(first["step"], retry["step"])
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.capture(retry, activate, folder)
        with self.assertRaises(FileExistsError):
            self.capture(retry, activate, folder)
        self.assertEqual(activate.call_count, 2)
        paths = list(folder.glob("*.attempt"))
        self.assertEqual({p.read_text().strip() for p in paths}, {digest(first), digest(retry)})

    def test_reviewed_failure_sample_cannot_even_activate(self):
        self.review(self.request())
        retry = self.request()
        activate = Mock()
        with patch.object(
            joint.evidence.uuid, "uuid4", return_value=SimpleNamespace(hex="aborted sample")
        ):
            with self.assertRaisesRegex(ValueError, "stale activation"):
                self.capture(retry, activate, None)
        activate.assert_not_called()

    @contextmanager
    def activate(self, arm, cfg, sid):
        proof = dict(
            activation=cfg,
            sample_id=sid,
            runtime_sha256=self.f.policy["runtime_sha256"],
            rank_proofs={str(i): digest([sid, i]) for i in range(4)},
        )
        try:
            yield proof
        finally:
            proof["released"] = True

    def stream(self, i, key, sid, deadline, stop):
        yield dict(token_id=1)
        yield dict(token_id=2)
        yield dict(
            id=key,
            sample_id=sid,
            finish="stop",
            input_tokens=self.f.case["workloads"][i]["input_tokens"],
            prompt_sha256=self.f.ref[i][key]["prompt_sha256"],
        )

    def trial(self, folder, settle):
        f = self.f
        baseline = dict(
            profile=f.profile,
            plan=dict(
                identity_sha256=f.policy["runtime_sha256"],
                treatment_sha256=digest(f.case["baseline"]),
            ),
        )
        no_profile = Mock(side_effect=AssertionError("unexpected follow-up profile"))
        with patch.object(joint.switch_reprofile, "_read", return_value=baseline):
            return joint.trial(
                f.case,
                f.policy,
                f.profile,
                f.root,
                folder,
                history=[],
                references=f.ref,
                activate=self.activate,
                stream=self.stream,
                profile_step=no_profile,
                profile_activation=no_profile,
                profile_capture=no_profile,
                run_id="offline",
                settle_screen=settle,
                **self.inputs(),
            )

    def test_missing_and_stale_settlements_do_not_proceed(self):
        folder = self.f.root / "run"
        with self.assertRaisesRegex(ValueError, "settle_screen"):
            self.trial(folder, None)
        self.assertFalse(folder.exists())
        with self.assertRaisesRegex(ValueError, "append"):
            self.trial(folder, lambda *_: (self.allocation, digest(self.allocation)))
        self.assertTrue((folder / "stream.json").is_file())
        self.assertFalse((folder / "decision.json").exists())

    def test_replay_extended_lease_before_profile_or_more_trials(self):
        def settle(request, receipt):
            updated = deepcopy(self.allocation)
            header = updated["header"]
            marks = []
            for sample, ranks in joint.evidence.separation.identities(receipt):
                start = len(marks) * 10**11
                marks.append(
                    dict(
                        sample_sha256=sample,
                        ranks_sha256=digest(ranks),
                        start_ns=start,
                        end_ns=start + 10**11,
                    )
                )
            updated["leases"].append(
                dict(
                    step=request["step"],
                    devices=4,
                    lease_sha256=digest("reserved"),
                    release_sha256=digest("released"),
                    start_ns=0,
                    end_ns=header["limit_ns"],
                    clock_sha256=header["clock_sha256"],
                    hardware_sha256=header["hardware_sha256"],
                    activations=marks,
                )
            )
            return updated, digest(updated)

        result = self.trial(self.f.root / "paid", settle)
        self.assertIsNone(result["comparison"])
        self.assertIsNone(result["next_preview"])
        self.assertEqual(result["decision"]["action"], "budget_review")
        budget = result["decision"]["screen_budget"]
        self.assertEqual(budget["overrun_ns"], 3 * 10**15)
        self.assertEqual(budget["settlement"]["actual_ns"], [4 * 10**15])

        def exact(request, receipt):
            source, _ = settle(request, receipt)
            source["leases"][0]["end_ns"] = source["header"]["limit_ns"] // 4
            return source, digest(source)

        # A passed treatment can consume the exact cap and leave no room
        # for required validation. This is a stop even without an overrun.
        self.f.policy.update(ttft_ratio=1e9, tpot_ratio=1e9, throughput_ratio=1e-9)
        folder = self.f.root / "no-reserve"
        result = self.trial(folder, exact)
        self.assertTrue(result["observations"][-1]["screening_pass"])
        self.assertEqual(result["decision"]["action"], "budget_review")
        self.assertEqual(result["decision"]["screen_budget"]["overrun_ns"], 0)
        self.assertIsNone(result["comparison"])
        self.assertIsNone(result["next_preview"])
        self.assertTrue((folder / "stream.json").is_file())
        self.assertTrue((folder / "decision.json").is_file())


if __name__ == "__main__":
    unittest.main()
