"""CPU-only process races, settlement and coordinator integration. No model or accelerator."""

from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_settlement as billing
    import switch_cycle_engine_cases as fx

digest = billing.digest


def _grant(**updates):
    return dict(
        dict(
            schema="switch-ascend-grant/v1",
            scope="cpu_test",
            allocation_sha256=digest("one"),
            review_sha256=digest("review"),
            hardware_sha256=digest("host"),
            resources=[0],
            limit_ns=10**15,
            expires_unix_ns=time.time_ns() + 600 * 10**9,
        ),
        **updates,
    )


class TestCoordinator(unittest.TestCase):
    def test_real_clock_funded_screen_and_reprofile(self):
        helper = fx.EngineCycle
        helper.setUpClass()
        self.addCleanup(helper.doClassCleanups)
        host = helper()
        host.setUp()
        self.addCleanup(host.doCleanups)
        host.inputs = deepcopy(host.inputs)
        case = host.inputs["case"]
        case["price"]["reprofile_s"] = 1
        review = host.inputs["review"]
        review["case_sha256"] = digest(case)
        host.inputs["review_sha256"] = digest(review)
        grant = _grant(
            resources=list(range(4)),
            hardware_sha256=review["hardware_sha256"],
            review_sha256=digest(review),
        )
        meter = billing.Settlement(
            host.root, grant=grant, grant_sha256=digest(grant), approve=host.authorize
        )
        host.authorize = meter.authorize
        host.audit = meter.observe
        host.settle_screen = meter.settle_screen
        host.settle_reprofile = meter.settle_reprofile
        profile, activate = host.open_profile, host.activate
        host.open_profile = lambda sid, cfg: meter.profile(profile(sid, cfg), sid)
        host.activate = lambda *args: meter.screen(activate, *args)
        book = fx.cycle.dispatch.prepare(**host.inputs)["reserves"]
        allocation = meter.allocation_for(book)
        real = fx.cycle.joint.evidence._batch

        def controlled(stream, sid, *args):
            data = real(stream, sid, *args)
            # Only the screening score is controlled. The enclosing lease, activation
            # windows and release samples come from unmodified monotonic clocks.
            scale = 2 if host.activations[sid] == "control" else 1
            time.sleep(0.008)
            for row in data:
                row.update(first_ms=scale, last_ms=scale * 2, end_ms=scale * 3)
            return data

        with patch.object(fx.cycle.joint.evidence, "_batch", controlled):
            result = host.invoke(diagnostic_only=True, allocation=allocation)
        self.assertEqual(result["action"], "diagnostic_only", result.get("action"))
        self.assertTrue(result["steps"][0]["profile_change"])
        self.assertEqual(
            set(meter.report()["by_purpose_card_ns"]), {"baseline", "screen", "reprofile"}
        )
        self.assertTrue(all(x > 0 for x in meter.report()["by_purpose_card_ns"].values()))
        self.assertFalse(meter.report()["pending"])
        restored = billing.Settlement(
            host.root,
            grant=grant,
            grant_sha256=digest(grant),
            approve=self.fail,
            allocation=allocation,
        )
        self.assertEqual(restored.report(), meter.report())


class TestLeases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.grant = _grant()

    def open(self, grant=None, approve=digest):
        g = grant or self.grant
        return billing.Settlement(self.root, grant=g, grant_sha256=digest(g), approve=approve)

    def test_real_process_exclusion_and_release(self):
        m = self.open()
        code = """
import sys,json,time
sys.path.insert(0,sys.argv[1])
import switch_ascend_lease as meter
g=json.loads(sys.argv[3])
g['allocation_sha256']=meter.digest('independent')
g['resources']=[0,1]
x=meter.Meter(sys.argv[2],grant=g,grant_sha256=meter.digest(g))
try:
    x.begin('cpu_test',{})
except FileExistsError:
    sys.exit(15)
x.finish(meter.digest(time.perf_counter_ns()))
"""

        def run():
            import json

            return subprocess.run(
                [sys.executable, "-B", "-c", code, SCRIPTS, str(self.root), json.dumps(self.grant)],
                timeout=20,
                check=False,
            ).returncode

        m.begin("cpu_test", {})
        self.assertEqual(run(), 15)
        m.finish(digest(time.perf_counter_ns()))
        self.assertEqual(run(), 0)
        self.assertEqual(self.open().report(), m.report())
        self.assertGreater(m.report()["settled_card_ns"], 0)

    def test_approval_expiry_and_crash_quarantine(self):
        req = dict(action="baseline", review_sha256=self.grant["review_sha256"])
        bad = self.open(approve=lambda req: True)
        bad.allocation_for({})
        with self.assertRaisesRegex(ValueError, "unapproved"):
            bad.authorize(req)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.open(_grant(expires_unix_ns=1)).guard()
        m = self.open()
        m.begin("cpu_test", {})
        m.abort()
        with self.assertRaisesRegex(ValueError, "interrupted lease"):
            self.open()
        with self.assertRaises(FileExistsError):
            self.open(_grant(allocation_sha256=digest("other"))).begin("cpu_test", {})

    def test_missing_release_and_changed_original(self):
        m = self.open()
        m.begin("cpu_test", {})
        with self.assertRaisesRegex(ValueError, "release"):
            m.finish("none")
        m.finish(digest(time.perf_counter_ns()))
        path = next(m.folder.glob("*.json"))
        path.write_bytes(path.read_bytes().replace(b"cpu_test", b"cpu_fake"))
        with self.assertRaisesRegex(ValueError, "changed allocation"):
            self.open()

    def test_dead_process_and_expired_current_lease_do_not_reset_the_clock(self):
        import json

        code = """
import sys, json, os
sys.path.insert(0,sys.argv[1])
import switch_ascend_lease as meter
g=json.loads(sys.argv[3])
m=meter.Meter(sys.argv[2],grant=g,grant_sha256=meter.digest(g))
m.begin('cpu_test',{})
os._exit(16)
"""
        child = subprocess.run(
            [sys.executable, "-B", "-c", code, SCRIPTS, str(self.root), json.dumps(self.grant)],
            timeout=20,
            check=False,
        )
        self.assertEqual(child.returncode, 16)
        with self.assertRaisesRegex(ValueError, "unsettled"):
            self.open().assert_released()
        grant = _grant(resources=[1], allocation_sha256=digest("separate"), limit_ns=100_000_000)
        m = self.open(grant)
        m.begin("cpu_test", {})
        time.sleep(0.11)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            m.guard()
        m.finish(digest(time.perf_counter_ns()))
        self.assertGreater(m.report()["overrun_card_ns"], 0)
        with self.assertRaisesRegex(ValueError, "over-budget"):
            m.assert_released()
        with self.assertRaisesRegex(ValueError, "exhausted"):
            self.open(grant).begin("cpu_test", {})

    def test_subprocess_activation_actual_clock_native_usage_and_idempotent_close(self):
        meter = self.open()
        allocation, _ = meter.allocation_for({})
        review = self.grant["review_sha256"]
        req = dict(step=0, screen_prefix_sha256=digest(allocation))
        meter.authorize(
            dict(action="screen_and_reprofile", request_sha256=digest(req), review_sha256=review)
        )

        @contextmanager
        def screen(name, config, sid):
            proof = dict(sample_id=sid, rank_proofs={"0": digest(time.perf_counter_ns())})
            yield proof
            proof["released"] = True

        with meter.screen(screen, "control", {}, digest("screen")) as proof:
            time.sleep(0.001)
        stream = dict(request_sha256=digest(req), cells=[dict(pairs=[[proof]])])
        meter.settle_screen(req, stream)
        spec = dict(hardware_sha256=self.grant["hardware_sha256"], devices=1)
        plan = dict(scope="fixture", arms=dict(new_native=spec), warmups=0)
        payload = dict(plan=plan, decision={}, price={}, limit_ns=10**11)
        common = dict(plan_sha256=digest(plan), decision_sha256=digest({}), review_sha256=review)
        meter.authorize(dict(common, action="open_register", limit_ns=payload["limit_ns"]))
        # A one-slot CPU test cannot pass the full workload gate. Only shorten admission.
        with patch.object(
            billing.budget, "account", return_value=dict(eligible_for_review=True, outstanding_ns=1)
        ):
            initial = meter.register(payload)
        task = initial["task_sha256"]
        meter.authorize(dict(common, section=["front", "batches"], task_sha256=task))
        sid = digest("sample")

        class Worker:
            def launch(self):
                self.proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        "import sys;print('ready',flush=True);sys.stdin.buffer.read(1)",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )

            def state(self):
                require_ready = self.proc.stdout.readline().strip()
                if require_ready != b"ready":
                    raise ValueError("missing standalone CPU worker")
                return dict(sample_sha256=sid, activation_sha256=digest([sid, self.proc.pid]))

            def release(self):
                self.proc.communicate(b"x", timeout=10)
                return dict(sample_sha256=sid, released=self.proc.returncode == 0, quiescent=True)

        owner = meter.session(Worker(), "new_native", sid)
        owner.launch()
        try:
            start = owner.state()
            begin = time.perf_counter_ns()
            time.sleep(0.002)
            end = time.perf_counter_ns()
        finally:
            exit_row = owner.release()
        release = dict(
            exit_row,
            activation_sha256=start["activation_sha256"],
            ranks=[dict(released=True, release_sha256=digest([start, exit_row]))],
        )
        event = dict(
            schema="switch-rewrite-engine/v1",
            completed=True,
            start=start,
            end=release,
            task_sha256=task,
        )
        meter.observe(event)
        arm = dict(
            start, name="new_native", groups=[dict(start_ns=begin, requests=[dict(end_ns=end)])]
        )
        receipt = dict(
            section="batches", control="new_native", batches=[dict(batch=1, rounds=[[arm]])]
        )
        request = dict(
            section=["front", "batches"],
            plan_sha256=digest(plan),
            receipt=receipt,
            activations=[event],
            previous=initial,
            receipts_sha256=[digest(receipt)],
            idempotency_key=digest([task, digest(receipt)]),
        )
        with self.assertRaisesRegex(ValueError, "changed benchmark"):
            meter.settle(dict(request, activations=[]))
        closed = meter.settle(request)
        real = billing.usage._account(plan, [receipt], [digest(receipt)], closed["ledger"], set())
        self.assertEqual(real["card_ns"], meter.report()["by_purpose_card_ns"]["benchmark"])
        self.assertEqual(real["parts_card_ns"]["measured"], end - begin)
        self.assertEqual(self.open().settle(request), closed)
        with self.assertRaisesRegex(ValueError, "matching released"):
            self.open().settle(dict(request, receipt={}))
