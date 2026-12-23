"""Synthetic host-only checks for S103. No service or device is started."""
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import admission103 as reader
import first57 as f
import state38


class Layout(unittest.TestCase):
    def test_order_and_membership_are_different(self):
        x = [("request-00", 0, 4096, 0), ("request-01", 0, 3968, 0)]
        change = reader.contrast(x, x[::-1])
        self.assertTrue(change["reordered_shared"] and change["same_members"])
        self.assertEqual(change["changed_span_or_draft"], [])
        y = [("request-02", 0, 4096, 0), x[1]]
        change = reader.contrast(x, y)
        self.assertTrue(change["same_shape"])
        self.assertFalse(change["same_members"] or change["reordered_shared"])
        self.assertEqual(change["only_A"], ["request-00"])
        self.assertEqual(change["only_B"], ["request-02"])
        self.assertEqual(change["query_rows"], [8064, 8064])
        y = [("request-00", 16384, 4096, 0), x[1]]
        change = reader.contrast(x, y)
        self.assertTrue(change["same_members"] and change["same_shape"])
        self.assertEqual(change["changed_span_or_draft"], ["request-00"])

    def test_cli_errors_do_not_echo_data(self):
        with patch.object(sys, "argv", ["admission103.py", "."]), \
                patch.object(reader, "run", side_effect=ValueError("private log and paths")), \
                patch.object(sys, "stdout", new_callable=StringIO) as stream:
            self.assertEqual(reader.main(), 3)
        self.assertEqual(json.loads(stream.getvalue())["status"], "incomplete_evidence")
        self.assertNotIn("private", stream.getvalue())


class SyntheticPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the repository's synthetic TP4 observer + HTTP fixture.
        from test_probe23 import TestLaunch
        base = Path(__file__).resolve().parent
        with patch.object(sys, "path", list(sys.path)):
            p, obs = f.readers(base, base)
        source = TestLaunch()
        source.setUp()
        cls.addClassCleanup(source.doCleanups)
        arms = []
        for role in ("Aobs", "Bobs"):
            (arm, _, _), owner, _ = source.observed(role)
            root = owner/role
            cases = {obs.token_hash(k): row for k, row in zip(source.ctx.prompts, arm["rows"])}
            side = reader.read_arm(root, cases, obs.fc.read(root/"ENTRY_PLAN.json"), arm["summary"], p, obs)
            if side.layout != arm["layout"] or side.events != arm["events"]:
                raise AssertionError("binder did not preserve the synthetic sampler")
            arms.append(side)
        cls.a, cls.b = arms

    def test_real_readers_and_redacted_summary(self):
        # The existing synthetic pair has identical layouts. Exercise the
        # independent report path without inventing a layout change in it.
        with patch.object(reader, "trajectory", return_value={}):
            report = reader.report(self.a, self.b, state38, {"differing_positions": {"ids": 1}})
        self.assertEqual(report["aggregate"]["anchors"], {"reduction": 32, "equal": 352})
        self.assertEqual(report["aggregate"]["exact_512"], 31)
        self.assertEqual(report["rows"]["request-04"][-1], 1)
        self.assertEqual(report["rows"]["request-04"][-5:-3], ["reduction", 1])
        self.assertFalse(any(report[k] for k in ("formal", "numerical_gate_passed",
                                                 "causal_attribution", "performance_credit")))
        text = json.dumps(report)
        for token in ("a"*64, "b"*64, "synthetic-", self.a.first["request-04"]["prompt"],
                      self.b.first["request-04"]["choice"]):
            self.assertNotIn(token, text)

    def test_missing_prompt_fails_closed(self):
        x = NS(first=self.a.first, layout=[[("private prompt", 0, 8064, 0)]])
        with self.assertRaises(KeyError):
            reader.frame(x, 1)

    def test_timeline_requires_archived_agreement(self):
        # A compact event fixture for the timeline only. The first different
        # layout precedes the first draft and the first measured output.
        a = NS(first=self.a.first, rows=self.a.rows)
        b = NS(first=self.b.first, rows=self.b.rows)
        for side, index in ((a, 2), (b, 3)):
            side.layout = [[], [(side.first[f.KEYS[index]]["prompt"], 0, 8064, 0)], []]
            side.events = [[NS(step=1 if i < 2 else 3, role="sample", draft=0)] * 512
                           for i in range(len(f.KEYS))]
        b.events[2][0] = NS(step=3, role="sample", draft=1)
        sealed = dict(layout_first=2, drafts_first=3, output_or_event_first=3,
                      matched_through_step=1, comparable_committed=1024)
        out = reader.trajectory(a, b, state38, sealed)
        self.assertEqual(out["first_layout"]["only_A"], ["request-00"])
        self.assertEqual(out["prior_measured_outputs"], 0)
        self.assertEqual(out["prior_warmup_outputs"], 1024)
        with self.assertRaisesRegex(f.Invalid, "step mismatch"):
            reader.trajectory(a, b, state38, dict(sealed, drafts_first=2))
        for side in (a, b):
            side.events[2][1] = NS(step=1, role="sample", draft=0)
        with self.assertRaisesRegex(f.Invalid, "warmup coverage"):
            reader.trajectory(a, b, state38, dict(sealed, comparable_committed=1025))


if __name__ == "__main__":
    unittest.main()
