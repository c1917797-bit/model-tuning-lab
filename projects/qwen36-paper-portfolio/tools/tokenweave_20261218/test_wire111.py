"""Synthetic local HTTP 422 receiver. No model or original-host files."""
import json
import unittest
from unittest.mock import patch

import wire111 as m
from test_wire41 import fixture


class Ready(unittest.TestCase):
    def test_packets_and_dispatch_clock(self):
        batches = []
        audit = m.w.audit

        def verify(c, out, received, release, done, trace, port):
            batches.append(trace)
            for x in trace:
                root = out/x["key"]
                stage = out/"encoding"/x["key"]
                encoded = m.w.read(stage/"receipt.json")
                rec = m.w.read(root/"receipt.json")
                self.assertEqual(rec["encoder_submit_ns"], encoded["submit_ns"])
                self.assertEqual((root/"request.json").read_bytes(), (stage/"request.json").read_bytes())
                self.assertLessEqual(encoded["submit_ns"], x["encoded_ns"])
                self.assertLessEqual(x["encoded_ns"], release)
                self.assertLessEqual(release, rec["submit_ns"])
                self.assertLessEqual(rec["submit_ns"], x["connect_ns"])
            self.assertEqual(len({x["dispatch_ns"] for x in trace}), 1)
            self.assertLessEqual(max(x["posted_ns"] for x in trace), min(x["connect_ns"] for x in trace))
            return audit(c, out, received, release, done, trace, port)

        with patch.object(m.w, "audit", verify), patch.object(m.pump, "Wire", m.ReadyWire):
            order = m.w.burst(fixture(65536), True)
        self.assertEqual(len(batches), 1)
        self.assertEqual(set(order), set(m.pump.KEYS))

    def test_balanced_and_no_sensitive_data(self):
        seen = []
        base = m.pump.Wire

        def batch(c, mode):
            self.assertTrue(mode)
            seen.append(m.pump.Wire)
            return m.pump.KEYS

        with patch.object(m.w, "burst", batch):
            out = m.run(fixture(65536), 2)
        self.assertEqual(seen, [base, m.ReadyWire, m.ReadyWire, base])
        self.assertIs(m.pump.Wire, base)
        self.assertEqual(out["synthetic_http_422"], 136)
        self.assertFalse(any(out[k] for k in ("formal", "worker_observed", "throughput_claim", "server_inference")))
        self.assertNotRegex(json.dumps(out), r"request-\d\d|prompt|token_ids|[a-f0-9]{64}")

    def test_no_retry_after_failure(self):
        base = m.pump.Wire
        with patch.object(m.w, "burst", side_effect=[m.pump.KEYS, ValueError("refused")]) as burst:
            with self.assertRaisesRegex(ValueError, "refused"):
                m.run(fixture(65536))
        self.assertEqual(burst.call_count, 2)
        self.assertIs(m.pump.Wire, base)


if __name__ == "__main__":
    unittest.main()
