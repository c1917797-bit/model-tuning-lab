"""Small private CPU protocol test. No production corpus, engine, grant or verdict."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import switch_ascend_control_cases as base
import switch_rank_runtime_cases as fx

with patch.object(sys, "path", [base.inventory.SCRIPTS, *sys.path]):
    import switch_rewrite_dataset as dataset

runner, budget, digest = base.runner, base.budget, base.digest


class MemorySession(fx.Session):
    def __init__(self, plan, name, sid):
        super().__init__(name, sid, None, 0)
        self.arm = plan["arms"][name]
        self.cfg = plan["preflight"]["profiles"]["configs"][name]
        self.members = self.members[:1]

    def step(self):
        if self.calls == 2:
            self.members[0].steps = []
            self.calls = 0
        return super().step()


def _example(prompts):
    plan = budget.workload.plan(fx.sample_plan()["arms"], max_tokens=8)
    cfg = dict(fx.base.CFG, tp=1, dp=1, pp=1, mtp=0, max_num_seqs=16, batch=16)
    configs = {name: dict(cfg) for name in plan["arms"]}
    configs["new_optimized"]["prefill_chunk"] = 64
    requests = {
        k: dict(input_ids_sha256=digest(list(s.encode())), input_tokens=len(s))
        for k, s in prompts.items()
    }
    plan["preflight"] = dict(
        profiles=dict(new=dict(control_study=runner.pricing.PURPOSE), old={}, configs=configs),
        engine_inputs_checked=True,
        tokens=dict(new=dict(requests=requests, vocab_size=256)),
        settings_sha256={k: budget.prep.settings(c, True) for k, c in configs.items()},
    )
    return plan


class RoundTrip(unittest.TestCase):
    def test_registered_front_pair_reconciles_then_refuses_cpu_as_evidence(self):
        # Replace fixture entry checks only. Keep both collectors, Rank workers,
        # activation matching, quote, admission and all cumulative settlement in place.
        with tempfile.TemporaryDirectory() as root:
            with patch.object(sys, "path", [base.inventory.SCRIPTS, *sys.path]):
                self.exercise(Path(root))

    def exercise(self, root):
        prompts = {digest(["cpu", i]): f"item-{i}" for i in range(81)}
        with (
            patch.multiple(dataset, COMMON=80, ROWS=81, SHA256=digest("cpu dataset")),
            patch.multiple(budget.workload, COMMON=80, ROWS=81, corpus=lambda *_: prompts),
            patch.object(budget.prep, "check"),
            patch.object(runner, "_on_device", side_effect=lambda r: r["scope"] == "cpu_test"),
        ):
            plan = _example(prompts)
            price = base._price(plan)
            job = runner.control._job(plan, price)
            grant = dict(
                schema="switch-ascend-grant/v1",
                scope="cpu_test",
                resources=[0],
                allocation_sha256=digest("cpu ledger"),
                hardware_sha256=job["hardware_sha256"],
                review_sha256=digest(job),
                limit_ns=10**14,
                expires_unix_ns=time.time_ns() + 60 * 10**9,
            )
            approvals = []

            def approve(req):
                approvals.append(req)
                return digest(req)

            meter = runner._Meter(root, grant=grant, grant_sha256=digest(grant), approve=approve)

            def open_session(name, sid):
                return meter.session(MemorySession(plan, name, sid), name, sid)

            runtime = SimpleNamespace(
                billing=meter,
                open_session=open_session,
                authorize=meter.authorize,
                settle=meter.settle,
                audit=meter.observe,
                timeout=10,
            )
            payload = dict(plan=plan, price=price, limit_ns=grant["limit_ns"])
            result = runner._collect(runtime, payload, root)
            self.assertEqual(len(approvals), 3)
            doc = result["evidence"]
            self.assertEqual(doc["settlement"]["settlements"], 2)
            self.assertFalse(doc["settlement"]["pending"])
            self.assertEqual([len(s) for s in doc["activations"]], [32, 32])
            rows, observation = runner.replay(plan, doc)
            self.assertEqual([r["batch"] for r in rows], [1, 5, 8, 16])
            self.assertGreater(observation["charged_ns"], 0)
            changed = deepcopy(doc)
            changed["settlement"]["head_sha256"] = digest("different")
            with self.assertRaisesRegex(ValueError, "settlement head"):
                runner._history(plan, changed)
            changed["owners"][0]["purpose"] = "screen"
            with self.assertRaisesRegex(ValueError, "control authorization"):
                runner._history(plan, changed)
        with self.assertRaisesRegex(ValueError, "different control review"):
            with patch.object(budget.prep, "check"):
                runner._history(plan, doc)
        with self.assertRaisesRegex(ValueError, "fully released"):
            runner.replay(plan, doc)
