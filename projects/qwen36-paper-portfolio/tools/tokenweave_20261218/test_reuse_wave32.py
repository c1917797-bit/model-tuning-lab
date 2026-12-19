"""Offline contracts for the Q32 B-only adapter. No server, worker or device."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import reuse_wave32 as reuse


def mixed(n):
    return [["context", 16128, n-2, 0], ["decode", 32768, 2, 1]]


def synthetic_arm(index):
    rows = [dict(request=str(i), cached=16128, ids=[i]*512, widths=[1]*512,
                 submit=i, first=i+100) for i in range(34)]
    event = reuse.base.observed.Event(1, 0, 0, 1, 1, False, "direct", None, None, 32768, 1)
    # First frame is outside the measured suffix. The odd frame is ineligible.
    layout = [mixed(n) for n in (7198, 7170, 7172, 7172, 7171)]
    steps = [reuse.base.observed.geometry(f, 32768) for f in layout[1:]]
    return dict(rows=rows, events=[[event]*512 for _ in rows], layout=layout,
                steps=steps, pid=index, release=index, arrivals=list(range(32)),
                dispatched=list(range(32)), first=list(range(32)),
                summary=dict(sse_set_sha256=str(index), eligible_steps=3,
                             packet_widths={1: 16384}, admission=dict(measured_waves=[32])))


def fixture_reader(ctx):
    # The independent device readers have their own tests. Keep the actual
    # adapter, receipt digests, suffix selection, comparisons and gate flags.
    return ctx.read_b


class ReuseWave32(unittest.TestCase):
    def replace(self, module, name, value):
        p = patch.object(module, name, value)
        p.start()
        self.addCleanup(p.stop)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.helpers = root/"pressure02"
        self.helpers.mkdir()
        self.a, self.b = synthetic_arm(1), synthetic_arm(2)
        self.owner = root/"new-B"
        (self.owner/"Bobs").mkdir(parents=True)
        self.log = self.owner/"Bobs"/"server.stdout"
        self.log.write_text(f"weave-stream-workspace {reuse.depth.RESERVE}\n")
        (self.owner/"Bobs"/"server.stderr").write_text("")
        pins = {k: "sha-"+k for k in reuse.parent.TW}
        self.ctx = SimpleNamespace(scope=root, variant=root/"tw19depth6",
                                   variant_pins=pins, read_b=Mock(return_value=self.b))
        self.a_file = root/"tw19wave"/"tw19-wa-audit.json"
        self.a_file.parent.mkdir()
        self.a_file.write_text(json.dumps(dict(Aobs=self.a["summary"])))
        self.v_file = self.ctx.variant/"tw19-dv32-audit.json"
        self.v_file.parent.mkdir()
        self.verification = dict(owner=reuse.V_OWNER, mode="verify", true_same_input_check=True,
                                 eligible_steps=68, boundary_checks=51408, selected_rows=[7170, 7172],
                                 pins=pins.copy())
        self.v_file.write_text(json.dumps(self.verification))
        # Pin real fixture bytes. Digest and JSON decoding remain production code.
        self.replace(reuse, "A_REPORT", reuse.digest(self.a_file))
        self.replace(reuse, "V_REPORT", reuse.digest(self.v_file))
        self.setup_native = Mock(return_value=object())
        self.read_a = Mock(return_value=self.a)
        self.replace(reuse.parent.base, "setup", self.setup_native)
        self.replace(reuse.base, "audit", self.read_a)
        self.replace(reuse.depth, "bind_arm", fixture_reader)
        self.replace(reuse, "run", Mock(side_effect=AssertionError("unexpected launch")))

    def audit(self):
        return reuse.audit(self.ctx, self.helpers, self.owner)

    def test_only_q32_b_can_be_staged(self):
        for role, length in (("Aobs", 32768), ("Bobs", 65536), ("Aobs", 65536)):
            with self.subTest(role=role, length=length), self.assertRaises(ValueError):
                reuse.spec(role, length)
        original = reuse.parent.wave.spec("Aobs", 32768)["plugins"]
        spec = reuse.spec("Bobs", 32768)["plugins"]
        self.assertEqual(spec[:-1], original)
        self.assertEqual(spec[-1]["key"], "q38_weave")
        self.assertEqual(spec[-1]["env"]["Q38_WEAVE_MODE"], "measure")
        self.assertEqual(spec[-1]["files"].count("tw_lean.py"), 1)

    def test_reopens_exact_control_and_audits_only_new_b(self):
        result = self.audit()
        self.setup_native.assert_called_once_with(self.helpers, 32768, None)
        self.read_a.assert_called_once_with(self.setup_native.return_value,
                                            self.ctx.scope/"tw19-wa.fpq2QLkd", "Aobs")
        self.ctx.read_b.assert_called_once_with(self.ctx, self.owner, "Bobs")
        reuse.run.assert_not_called()
        self.assertEqual(result["reused_control_sha256"], reuse.digest(self.a_file))
        self.assertEqual(result["prior_verification_sha256"], reuse.digest(self.v_file))
        self.assertEqual(result["rows_without_prior_coverage"], [])
        self.assertEqual(result["comparison"]["measured_exact"], 32)
        self.assertEqual(result["comparison"]["measured_sampler_alignment"]["tokens"], 32*512)
        self.assertFalse(result["formal_performance"])
        self.assertFalse(result["native_free_scheduling"])
        self.assertTrue(result["server_admission_changed"])

    def test_rejects_control_report_even_if_json_equivalent(self):
        self.a_file.write_bytes(self.a_file.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError, "control report"):
            self.audit()
        self.read_a.assert_not_called()
        self.ctx.read_b.assert_not_called()

    def test_rejects_recomputed_a_drift_with_unchanged_report(self):
        self.a["summary"]["sse_set_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "control changed"):
            self.audit()
        self.ctx.read_b.assert_not_called()

    def test_rejects_changed_verification_report(self):
        self.v_file.write_bytes(self.v_file.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "verification report"):
            self.audit()
        self.ctx.read_b.assert_not_called()

    def test_refuses_wrong_verifier_even_after_fixture_repin(self):
        for key, value in (("owner", "wrong"), ("mode", "measure"), ("true_same_input_check", False),
                           ("boundary_checks", 51407), ("pins", dict(self.verification["pins"],
                                                                    **{"tw_live.py": "changed"}))):
            with self.subTest(field=key):
                self.v_file.write_text(json.dumps({**self.verification, key:value}))
                with patch.object(reuse, "V_REPORT", reuse.digest(self.v_file)):
                    with self.assertRaisesRegex(ValueError, "unqualified Q32 deployment"):
                        self.audit()
        self.ctx.read_b.assert_not_called()

    def test_counts_only_eligible_measured_rows_and_reports_gap(self):
        self.b["layout"][2:4] = [mixed(7188), mixed(7188)]
        self.b["steps"] = [reuse.base.observed.geometry(f, 32768) for f in self.b["layout"][1:]]
        result = self.audit()
        self.assertEqual(result["rows_without_prior_coverage"], [7188])
        self.assertFalse(result["formal_performance"])

    def test_rejects_takeover_count_mismatch(self):
        self.b["summary"]["eligible_steps"] += 1
        with self.assertRaisesRegex(ValueError, "takeover geometry"):
            self.audit()

    def test_rejects_mismatched_budget(self):
        self.log.write_text("weave-stream-workspace 11\n")
        with self.assertRaisesRegex(ValueError, "workspace"):
            self.audit()

    def test_cannot_compare_different_payloads_or_cache_hits(self):
        for key, value in (("request", "other"), ("cached", 0)):
            with self.subTest(field=key):
                with patch.dict(self.b["rows"][2], {key:value}):
                    with self.assertRaisesRegex(ValueError, "independence or APC"):
                        self.audit()


if __name__=="__main__":
    unittest.main()
