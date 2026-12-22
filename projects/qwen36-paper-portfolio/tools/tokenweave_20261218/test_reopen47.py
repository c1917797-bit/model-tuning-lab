"""Synthetic CPU controls. No access to a service, lease or captured tensors."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import reopen47 as r
from test_coverage43 import sample


def report():
    b = dict(tokens=r.TARGET, profile_markers=[])
    a = dict(tokens=r.TARGET, profile_markers=[r.RESERVE]*4)
    state = dict(ordered_exact=True, committed_exact=True, same_layout=True, committed=17408,
                 comparable_committed=17408, differing_positions={}, bonus_exact=True)
    return dict(gates=dict.fromkeys(r.ORIGINAL | {"capacity_exact"}, True), state=state,
                cache=dict(exact=True, prior_depth_exact=True, differences={}),
                candidate_capacity=b, native_capacity=a, binding=dict(capacity46=dict(candidate=b)),
                capacity_target_tokens=r.TARGET, profile_control_bytes=r.RESERVE,
                capacity_helper_sha256=r.PINS["tw_capacity.py"], capacity_match=True,
                replay_exact=True, logical_rows=dict(totals={}), focus_agreements={},
                alignment=dict(http=dict(warm_exact=2, measured_exact=32), same_layout=True,
                               measured_matches={}))


class Scoring(unittest.TestCase):
    def score(self, doc, status=0, measured=True):
        return r.judge(doc, status, dict(coverage_ok=True), dict(coverage_ok=measured))

    def test_exact_ordered_diagnostic_only(self):
        result = self.score(report())
        self.assertTrue(result["ordered_diagnostic_passed"])
        self.assertEqual(len(result["gates"]), 23)
        self.assertEqual(result["original_passed"], 22)
        self.assertFalse(any(r.SCOPE[key] for key in ("free_pair", "timing_authorized",
                         "performance_credit", "formal", "lossless_credit", "task_accuracy")))
        self.assertFalse(self.score(report(), measured=False)["ordered_diagnostic_passed"])

    def test_gates_are_never_dropped_or_coerced(self):
        for key in report()["gates"]:
            doc = report()
            doc["gates"].pop(key)
            with self.subTest(key), self.assertRaisesRegex(ValueError, "22\\+1"):
                self.score(doc)
        for k, v in (("coverage", 1), ("extra", True)):
            doc = report()
            doc["gates"][k] = v
            with self.assertRaises(ValueError):
                self.score(doc)
        doc = report()
        doc["state"]["bonus_exact"] = False
        with self.assertRaisesRegex(ValueError, "false state"):
            self.score(doc)

    def test_nonmatching_capacity_or_other_rejection(self):
        doc = report()
        doc["native_capacity"]["tokens"] = 735281
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.score(doc)
        doc["replay_exact"] = doc["gates"]["capacity_exact"] = doc["capacity_match"] = False
        result = self.score(doc, 2)
        self.assertFalse(result["ordered_diagnostic_passed"])
        self.assertEqual(result["failed_gates"], ["capacity_exact"])
        self.assertEqual(result["original_passed"], 22)
        with self.assertRaises(ValueError):
            self.score(doc, 0)
        doc = report()
        doc["cache"]["exact"] = doc["gates"]["cache_exact"] = doc["replay_exact"] = False
        doc["cache"]["differences"] = {"ssm": 1}
        self.assertEqual(self.score(doc, 2)["failed_gates"], ["cache_exact"])

    def test_actual_measured_graph_not_warmup(self):
        for full in (True, False):
            frames, records, phases = sample(full)
            scan = r.c.scan(frames, records, phases)
            n = len(frames)
            common = dict(owner=r.B, steps=n, source="observer")
            s = dict(common, committed=17408, measured=16384, warmup=1024)
            cache = dict(common, candidate=True, ranks=4, layers=64, hashes=512*n,
                         target_active_writes_only=True, prior_depth_exact=True,
                         graph_internals=False, draft_model_state=False, totals_over_ranks={})
            doc = dict(owner=r.B, observer="observer", sampler=s, cache_summary=cache,
                       observed=dict(owner=r.B, matched_http_tokens=17408))
            result = r.arm(doc, scan, True)
            self.assertEqual(result["coverage_ok"], full)
            self.assertGreater(result["graph"]["warmup"]["pure_decode"]["FULL"], 0)
            scan["measured"]["ranks"][0]["replay_calls"] += 1
            self.assertFalse(r.arm(doc, scan, True)["coverage_ok"])

    def test_direct_and_fallback_coverage(self):
        d = dict(unverified_shape_layer_count=0, direct_calls=54336, verified_calls=0,
                 fallback_per_rank=dict(layout=384, unverified_shape=48), steps=292,
                 inferred_projection_steps=271, measured_projection_steps_per_rank=1,
                 boundary_checks_in_measure=0)
        b = dict(observed=dict(vtc22=d, uncovered_rows=[], eligible_steps=271),
                 prior=dict(verified_direct=53952, proof_sha256=r.c.PROOF))
        self.assertEqual(r.direct(b)["fallback_calls"], 1728)
        for key, v in (("direct_calls", 54335), ("verified_calls", 1),
                       ("measured_projection_steps_per_rank", 271)):
            with patch.dict(d, {key: v}), self.assertRaises(ValueError):
                r.direct(b)


class Reopen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.owner = self.root/"tw46-r1.test"
        self.owner.mkdir()
        self.j = self.root/"D"/"tw46-cap.peEoMEGs"
        self.relay = self.j/"relay46"
        self.relay.mkdir(parents=True)
        self.h = self.j.parent/"tw41-cache.7FXX4Eoi"
        self.h.mkdir()
        (self.relay/"identity").write_text("2115811 702065005\n")
        for path in (self.j/"audit-exit", self.relay/"exit"):
            path.write_text("2")
        (self.owner/"exit_code").write_text("0")
        (self.owner/"SHA256SUMS").write_bytes(b"fixture")
        (self.j/"audit.json").write_bytes(b'{"replay_exact": false}\n')
        (self.j/"plan.json").write_bytes(b"{}\n")
        listing = self.j/(self.owner.name+".evidence")
        def line(path, name):
            return r.sha(r.blob(path))+"  "+name+"\n"
        listing.write_text("".join(line(p, "./"+p.name) for p in self.owner.iterdir()))
        (self.relay/"log").write_text(line(listing, str(listing))+
                                       line(self.owner/"SHA256SUMS", "SHA256SUMS")+
                                       line(self.j/"audit.json", "audit.json"))

    def test_owner_listing_and_terminal(self):
        self.assertEqual(r.terminal(self.j)[:2], (self.owner, 2))
        (self.relay/"exit").write_text("0")
        with self.assertRaisesRegex(ValueError, "relay exit"):
            r.terminal(self.j)
        (self.relay/"exit").write_text("2")
        (self.owner/"late").write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "incomplete owner"):
            r.terminal(self.j)
        (self.root/"tw46-r1.other").mkdir()
        with self.assertRaisesRegex(ValueError, "owner inventory"):
            r.terminal(self.j)

    def test_read_only_subprocess_and_byte_identity(self):
        with patch.object(r.subprocess, "run") as invoke:
            for action, status in (("plan", 0), ("audit", 2)):
                saved = r.blob(self.j/(action+".json"))
                invoke.return_value = NS(stdout=saved, returncode=status)
                values = (self.h, self.j, self.owner, action, status)
                self.assertEqual(r.rebuild(*values), json.loads(saved))
                cmd = invoke.call_args.args[0]
                self.assertEqual(cmd[3:5], [action, "R"])
                self.assertNotIn("run", cmd)
                self.assertEqual(cmd[cmd.index("--candidate")+1], self.root/r.B)
                self.assertNotIn("QWEN_RUN_EVIDENCE", invoke.call_args.kwargs["env"])
                invoke.return_value.stdout = saved + b" "
                with self.assertRaisesRegex(ValueError, "drift"):
                    r.rebuild(*values)
            invoke.reset_mock()
            with self.assertRaisesRegex(ValueError, "read-only"):
                r.rebuild(self.h, self.j, self.owner, "run", 0)
            invoke.assert_not_called()

    def test_incomplete_is_distinct_from_rejection(self):
        with patch("sys.argv", ["reopen47.py", str(self.h), str(self.j)]), \
                patch.object(r.subprocess, "run") as invoked, patch("builtins.print") as saved:
            self.assertEqual(r.main(), 1)
            doc = json.loads(saved.call_args.args[0])
            self.assertEqual(doc["status"], "incomplete_evidence")
            self.assertFalse(doc["ordered_diagnostic_passed"])
            invoked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
