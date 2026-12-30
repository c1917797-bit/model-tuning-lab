"""CPU-only coordinator, private lease files and fake streams. No service is launched."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, str(Path(__file__).parent), *sys.path]):
    import switch_ascend_host as host
    import switch_ascend_settlement_cases as billing
    import switch_concurrent_budget_cases as data
    import switch_concurrent_dispatch as dispatch
    import switch_concurrent_link as link
    from switch_trial import digest


class _Coordinator(unittest.TestCase):
    supervisor = None

    @classmethod
    def setUpClass(cls):
        class Inputs(data.ConcurrentBudget):
            pass

        Inputs.setUpClass()
        cls.plan = Inputs.entry["plan"]
        cls.hold = dict(
            concurrent_review_sha256=digest(Inputs.approval), concurrent_reserve_ns=Inputs.service
        )
        if cls.supervisor is not None:
            p = cls.plan.pop("preflight")
            p["profiles"]["new"]["concurrent_validation"]["supervisor"] = cls.supervisor
            cls.plan["preflight"] = data.online.prep._build(
                cls.plan, p["profiles"], p["tokens"], p["manifests"]
            )
            with patch.object(sys, "path", [SCRIPTS, *sys.path]):
                cls.hold = dispatch.online.commitment(cls.plan)

    def setUp(self):
        f = self.fixture = billing.TestLeases()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.grant.update(
            resources=[3, 1, 2, 0],
            hardware_sha256=self.plan["arms"]["new_native"]["hardware_sha256"],
        )
        parent, initial, _, _ = f._register(plan=self.plan)
        manifest = f._paid_sections(parent, initial)
        self.fixed_ns = parent.report()["settled_card_ns"]
        self.grant = dict(
            f.grant,
            allocation_sha256=link.allocation(self.plan, manifest),
            review_sha256=self.hold["concurrent_review_sha256"],
            limit_ns=self.hold["concurrent_reserve_ns"],
        )
        self.handles = []
        self.fault = None
        self.options = dict(
            grant=self.grant,
            grant_sha256=digest(self.grant),
            head_sha256=None,
            factory=self.factory,
            approve=lambda pin, job: pin == digest(self.grant),
            sessions=1,
        )
        self.controller = self.instance(parent, self.options)
        # A CPU fixture cannot establish an engine pass. Isolate that upstream prerequisite
        # while exercising the actual scheduler, journal and service reducer.
        score = dict(passed=True, observation=dict(task_sha256=digest(manifest)))
        self.result = dict(
            plan=self.plan,
            completed_sections=4,
            progress_sha256=digest("final"),
            evidence=dict(
                receipts=[dict(step=i) for i in range(4)],
                accounting=dict(task_manifest=manifest, task_sha256=digest(manifest)),
            ),
            performance=score,
            **self.hold,
        )
        for stub in (
            patch.object(dispatch.metrics, "assess", return_value=deepcopy(score)),
            patch.object(dispatch.service.client, "request", side_effect=AssertionError),
            patch.object(dispatch.service.client, "identity", side_effect=AssertionError),
        ):
            stub.start()
            self.addCleanup(stub.stop)

    def factory(self, name, sid, hard):
        handle = data.online.Service(self.plan, name, sid, hard, self.fault)
        self.handles.append(handle)
        return handle

    def instance(self, parent, options):
        obj = host.Runtime.__new__(host.Runtime)
        obj.billing, obj.concurrent = parent, dispatch.options(options)
        obj.plan, obj.plan_pin, obj.patch_pin = self.plan, digest(self.plan), None
        return obj

    def advance(self, *, write=True, result=None):
        return self.controller.advance_concurrent(
            self.result if result is None else result, write=write
        )


class Builtin(_Coordinator):
    supervisor = "builtin"

    def test_external_factory_cannot_replace_builtin_before_first_lease(self):
        with self.assertRaisesRegex(ValueError, "different serving supervisor"):
            self.advance()
        self.assertFalse(self.handles)
        self.assertFalse((self.fixture.root / self.grant["allocation_sha256"]).exists())
        self.assertEqual(self.controller.billing.report()["settled_card_ns"], self.fixed_ns)


class External(_Coordinator):
    supervisor = "external"

    def test_restart_can_replay_but_cannot_switch_to_builtin(self):
        proof = self.advance()
        charged = self.controller.billing.report()
        restart = dict(self.options, head_sha256=proof["head_sha256"], factory=None)
        self.controller = self.instance(self.fixture.open(), restart)
        self.assertEqual(self.advance(write=False), proof)
        with self.assertRaisesRegex(ValueError, "different serving supervisor"):
            self.advance()
        self.assertEqual(len(self.handles), 1)
        self.assertEqual(self.controller.billing.report(), charged)


class Dispatch(_Coordinator):
    def test_partial_restart_exact_pin_and_read_only(self):
        h = self.controller
        before = set(self.fixture.root.iterdir())
        self.assertIsNone(self.advance(write=False))
        self.assertEqual(set(self.fixture.root.iterdir()), before)
        first = self.advance()
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual(first["root"], str(self.fixture.root.resolve()))
        self.assertIsNone(self.options["head_sha256"])
        self.assertEqual(h.concurrent_head_sha256, first["head_sha256"])
        self.assertEqual(first, self.advance(write=False))
        self.assertEqual(len(self.handles), 1)
        self.controller = self.instance(self.fixture.open(), self.options)
        with self.assertRaises(ValueError):
            self.advance()
        self.controller.concurrent.update(head_sha256=first["head_sha256"])
        second = self.advance()
        self.assertNotEqual(second["head_sha256"], first["head_sha256"])
        parent = self.controller.billing
        self.assertEqual(parent.state["concurrent"]["sessions"], 2)
        self.assertEqual(
            parent.report()["settled_card_ns"],
            self.fixed_ns + parent.state["concurrent"]["settled_card_ns"],
        )
        self.assertEqual([x.release_count for x in self.handles], [1, 1])
        self.controller.concurrent.update(head_sha256=first["head_sha256"])
        with self.assertRaises(ValueError):
            self.advance()
        self.assertEqual(len(self.handles), 2)

    def test_failure_is_debited_once_and_does_not_restart(self):
        self.fault = "timeout"
        self.controller.concurrent["sessions"] = 2
        failed = self.advance()
        parent = self.controller.billing
        self.assertEqual(parent.state["concurrent"]["status"], "failed")
        self.assertEqual(parent.state["concurrent"]["sessions"], 1)
        charged = parent.report()
        self.assertGreater(charged["settled_card_ns"], self.fixed_ns)
        self.assertEqual(self.advance(), failed)
        self.assertEqual(charged, parent.report())
        self.assertEqual(len(self.handles), 1)

    def test_complete_cpu_matrix_reconciles_every_lease_but_never_unlocks_quality(self):
        # Substitute only per-request timing. Use the actual approval, settlement,
        # supervisor lifecycle, parent/child journal and replay for every session.
        def capture(matrix, meter, handle, body, prompts, approve, tap):
            self.assertIsNone(tap)
            sample, _ = data.online.observation(matrix, issued=meter.active)
            for key in ("alias", "warmups", "rows"):
                body[key] = sample[key]

        with patch.object(dispatch.service, "_capture", side_effect=capture):
            self.controller.concurrent["sessions"] = 48
            proof = self.advance()
        parent = self.controller.billing
        summary = parent.state["concurrent"]
        self.assertEqual(len(self.handles), 48)
        self.assertEqual(summary["sessions"], 48)
        self.assertEqual(len(summary["proofs"]), 96)
        self.assertEqual(len(summary["comparisons"]), 8)
        self.assertTrue(all(x["comparison"]["passed"] for x in summary["comparisons"]))
        self.assertEqual(summary["status"], "pending")
        self.assertEqual(
            parent.report()["settled_card_ns"], self.fixed_ns + summary["settled_card_ns"]
        )
        self.assertEqual(self.advance(write=False), proof)
        self.assertEqual(len(self.handles), 48)
        with self.assertRaisesRegex(ValueError, "need_concurrent"):
            parent.require_concurrent(self.plan, summary)

    def test_scheduler_draft_binds_final_task_and_only_current_approval_can_resume(self):
        requests = []

        def provider(request, *, write):
            requests.append((deepcopy(request), write))
            self.assertEqual(request["grant"], self.grant)
            self.assertEqual(request["parent_grant_sha256"], digest(self.fixture.grant))
            self.assertEqual(request["progress_sha256"], self.result["progress_sha256"])
            self.assertEqual(
                request["task_sha256"], self.result["evidence"]["accounting"]["task_sha256"]
            )
            if not write and request["head_sha256"] is None:
                return None
            return dict(
                self.options,
                grant=request["grant"],
                grant_sha256=digest(request["grant"]),
                head_sha256=request["head_sha256"],
                sessions=1 if write else 0,
            )

        self.controller.concurrent = provider
        self.assertIsNone(self.advance(write=False))
        self.assertFalse(self.handles)
        first = self.advance()
        self.assertEqual(self.advance(write=False), first)
        self.assertEqual([w for _, w in requests], [False, True])
        self.assertEqual(requests[1][0]["remaining_sessions"], 48)
        self.assertEqual(requests[1][0]["next_job"]["concurrency"], 1)
        self.controller = self.instance(self.fixture.open(), None)
        with self.assertRaises(ValueError):
            self.advance(write=False)
        self.controller.concurrent = lambda *_, **kw: None
        with self.assertRaises(ValueError):
            self.advance()
        self.controller.concurrent = provider
        self.assertEqual(self.advance(write=False), first)
        current = requests[-1][0]
        self.assertEqual(current["head_sha256"], first["head_sha256"])
        self.assertEqual(current["previous_grant_sha256"], digest(self.grant))
        self.assertEqual(current["completed_sessions"], 1)
        self.assertEqual(current["remaining_sessions"], 47)
        self.assertEqual(current["next_job"]["arm"], "new_optimized")
        self.assertEqual(
            current["settled_card_ns"] + current["remaining_card_ns"], self.grant["limit_ns"]
        )
        self.assertEqual(len(self.handles), 1)

    def test_no_supervisor_or_replayed_fixed_proof_no_start(self):
        self.controller.concurrent = None
        self.assertIsNone(self.advance(result={}))
        self.controller.concurrent = dispatch.options(self.options)
        for change in (
            dict(completed_sections=3),
            dict(performance=dict(passed=True)),
            dict(concurrent_reserve_ns=self.grant["limit_ns"] - 1),
            dict(concurrent_review_sha256=digest("foreign")),
        ):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self.advance(result=dict(self.result, **change))
        self.controller.concurrent.update(approve=lambda *_: False)
        with self.assertRaises(ValueError):
            self.advance()
        self.assertFalse(self.handles)

    def test_foreign_resources_expiry_or_missing_prior_pin_cannot_dispatch(self):
        for change in (
            dict(resources=list(reversed(self.grant["resources"]))),
            dict(expires_unix_ns=self.grant["expires_unix_ns"] + 1),
            dict(limit_ns=self.grant["limit_ns"] - 1),
        ):
            grant = dict(self.grant, **change)
            self.controller.concurrent.update(grant=grant, grant_sha256=digest(grant))
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self.advance()
        self.controller.concurrent = dispatch.options(self.options)
        with (
            patch.object(dispatch.leases, "_clock", return_value=digest("different boot")),
            self.assertRaises(ValueError),
        ):
            self.advance()
        folder = self.fixture.root / self.grant["allocation_sha256"]
        folder.mkdir(mode=0o700, exist_ok=True)
        (folder / ".pending-unknown").write_text("unsettled")
        with self.assertRaises(ValueError):
            self.advance()
        self.assertFalse(self.handles)


if __name__ == "__main__":
    unittest.main()
