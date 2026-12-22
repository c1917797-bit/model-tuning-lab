"""Local-only fixtures. Never modify real CPU masks during the tests."""
from contextlib import contextmanager
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import ingress75 as m
from test_wire41 import fixture


@contextmanager
def masks():
    current = [frozenset({1,3,7})]
    calls = []

    def setter(tid, mask):
        if tid != 0:
            raise AssertionError("foreign affinity change")
        calls.append(mask)
        current[0] = mask

    def getter(tid):
        if tid != 0:
            raise AssertionError("foreign lookup")
        return current[0]

    with patch.object(m.os, "sched_getaffinity", getter, create=True), \
         patch.object(m.os, "sched_setaffinity", setter, create=True):
        yield current, calls


class TestSender(unittest.TestCase):
    def test_wire_and_receipts(self):
        self.assertEqual(m.w.digest(Path(m.w.__file__)),m.SOURCE)
        with masks() as (current,calls):
            baseline = current[0]
            for length, pin in ((32768,False),(65536,True)):
                c = fixture(length)
                with patch.object(m.w.pump,"Wire",side_effect=AssertionError("S42 pump")):
                    order, ns = m.burst(c,baseline,3,pin)
                self.assertEqual(set(order),set(m.w.KEYS[2:]))
                # Windows Python 3.9 can timestamp all 32 bodies in one
                # 15.6-ms clock tick. The production summary rejects zero.
                self.assertGreaterEqual(ns,0)
                if time.get_clock_info("monotonic").resolution <= 1e-6:
                    self.assertGreater(ns,0)
                self.assertEqual(current[0],baseline)
            self.assertEqual(calls,[{3},baseline])

    def test_restore_failure_and_success_before_audit(self):
        with masks() as (current,calls):
            baseline = current[0]
            # Failure during the original warmup, after listener startup.
            c = fixture(5)
            c.wire.request_case = lambda *a: (_ for _ in ()).throw(RuntimeError("bad payload"))
            with self.assertRaisesRegex(RuntimeError,"bad payload"):
                m.burst(c,baseline,7,True)
            self.assertEqual(calls,[{7},baseline])
            self.assertEqual(current[0],baseline)
            with self.assertRaisesRegex(ValueError,"sender CPU set drift"):
                with m._sender(baseline,999,True):
                    self.fail("unavailable cpu")
            with m._sender(baseline,3,False):
                self.assertEqual(current[0],baseline)
            self.assertEqual(calls,[{7},baseline])

    def test_after_receiver_before_generation(self):
        # The private bindings must not change wire41 globals for later runs.
        def receiver(c, candidate):
            self.assertEqual(m._get(),baseline)
            self.assertFalse(candidate)
            return globals()["submit"](c,4567,None,candidate)

        def sender(c, port, out, candidate):
            self.assertEqual(m._get(),{3})
            self.assertFalse(candidate)
            raise RuntimeError("sentinel")

        with masks() as (current,calls):
            baseline=current[0]
            with patch.object(m.w,"burst",receiver), patch.object(m.w,"submit",sender):
                with self.assertRaisesRegex(RuntimeError,"sentinel"):
                    m.burst(fixture(4),baseline,3,True)
                self.assertIs(m.w.submit,sender)
            self.assertEqual(calls,[{3},baseline])

    def test_alternation_and_summary(self):
        c = fixture(4)
        c.length = 65536
        native = 0

        def collect(ctx, mask, cpu, pin):
            nonlocal native
            if not pin:
                native += 1
            reverse = not pin and native % 2 == 0
            keys = m.w.KEYS[2:]
            return keys[::-1] if reverse else keys, 10 if pin else 20

        with masks(), patch.object(m,"burst",side_effect=collect) as recorder:
            result = m.run(c)
            self.assertEqual([x.args[-1] for x in recorder.call_args_list],
                             [False,True,True,False]*3)
            for runs,cpu in ((5,1),(6,2),(6,True)):
                with self.assertRaises(ValueError):
                    m.run(c,runs,cpu)
        self.assertEqual(result["sender_affinity"]["order"]["exact_pairs"],15)
        self.assertLess(result["mean_inversions_change"],0)
        self.assertEqual(result["median_last_body_change_ns"],-10)
        self.assertEqual(result["synthetic_http_422"],408)
        self.assertFalse(any(result[k] for k in ("timing_authorized","worker_observed",
            "model_run","throughput_claim","cpu_exclusive","numerical_gate_passed","formal")))
        self.assertNotRegex(json.dumps(result),r"[a-f0-9]{64}|request-\d\d|prompt|token_ids")

    def test_no_broken_cohort_or_missing_stamp(self):
        keys = m.w.KEYS[2:]
        for order,ns in ((keys[:-1],1),(keys[:-1]+keys[:1],1),(keys,0)):
            with self.assertRaises(ValueError):
                m.summarize([(keys,1),(order,ns)])
        with patch.object(m,"_get",return_value=frozenset([1])):
            c = fixture(4)
            c.length = 32768
            with self.assertRaises(ValueError):
                m.run(c)


if __name__=="__main__":
    unittest.main()
