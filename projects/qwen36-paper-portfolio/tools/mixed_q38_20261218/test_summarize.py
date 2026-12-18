import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_mix import timing
from summarize import SAMPLE, COUNTS, summarize


def fixture():
    arm = dict(warm_apc=[0,16128], measured_apc=16128, wall_s=128, output_tok_s=128)
    return dict(formal_comparison=False, graph_logs_present=True, A=arm, B=arm,
                event_times=[[dict(step=i, prefill_rows=7168, decode=1, counts=COUNTS.copy(),
                                   forward_ms=2000., total_ms={k: 10. for k in COUNTS})
                              for i in SAMPLE] for _ in range(4)])


class Timing(unittest.TestCase):
    def test_straggler(self):
        data = fixture()
        data["event_times"][3][1]["total_ms"]["fla_kernel"] = 20.
        report = summarize(data)
        self.assertEqual(report["frames"], 36)
        self.assertEqual(report["stream_pct"]["attention"], 0.5)
        self.assertEqual(report["samples"][1]["max_over_median"]["fla_kernel"], 2)

    def test_negative(self):
        for edit in (lambda r: r.pop(), lambda r: r[0].update(decode=3),
                     lambda r: r[2]["counts"].update(attention=15),
                     lambda r: r[3]["total_ms"].update(fla_call=float("nan"))):
            data = fixture()
            edit(data["event_times"][1])
            with self.assertRaises(ValueError):
                summarize(data)


class SampledFX(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.counts = {"linear.4096x5120": 48, "linear.24x5120": 1, "all_reduce": 129}
        self.raw = []
        for step in SAMPLE:
            ms = {k: [0.125 for i in range(n) if i == 0 or i % 8 == step % 8]
                  for k, n in self.counts.items()}
            self.raw.append(dict(number=step, lengths=[2,7168], starts=[32768,16128],
                                 pre=[1], forward_ms=2000., counts=self.counts, ms=ms))

    def audit(self, sampled=True):
        for rank in range(4):
            (self.root/f"timing-{rank}.jsonl").write_text(
                "\n".join(json.dumps(dict(row, rank=rank)) for row in self.raw))
        return timing(self.root, sampled=sampled)

    def test_offsets_and_counts(self):
        data = fixture()
        samples = data["event_times"] = self.audit()
        self.assertEqual(samples[0][0]["sample_counts"]["linear.4096x5120"], 7)
        self.assertEqual(samples[0][1]["sample_counts"]["linear.4096x5120"], 6)
        self.assertNotIn("total_ms", samples[0][0])
        report = summarize(data)
        self.assertNotIn("stream_pct", report)
        self.assertNotIn("rank_ms", report["samples"][0])
        self.assertEqual(report["total_calls"]["linear.4096x5120"], 48*36)
        self.assertEqual(report["sampled_calls"]["linear.4096x5120"], (8*7+6)*4)
        self.assertEqual(report["sampled_calls"]["linear.24x5120"], 36)
        self.assertEqual(report["samples"][1]["rank_sample_ms"]["linear.4096x5120"], [0.75]*4)

    def test_bad_offset_and_missing_calls(self):
        self.raw[1]["ms"]["linear.4096x5120"].append(0.25)
        with self.assertRaisesRegex(ValueError, "offset"):
            self.audit()
        del self.raw[1]["counts"]
        with self.assertRaisesRegex(ValueError, "format"):
            self.audit()

    def test_negative_event_hidden_by_sum(self):
        self.raw[0]["ms"]["all_reduce"][0] = -0.01
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.audit()

    def test_tampered_summary_and_legacy_fx_rejected(self):
        data = fixture()
        samples = data["event_times"] = self.audit()
        samples[0][1]["sample_counts"]["linear.4096x5120"] += 1
        with self.assertRaisesRegex(ValueError, "coverage"):
            summarize(data)
        for rank in samples:
            for frame in rank:
                frame["counts"] = frame.pop("sample_counts")
                frame["total_ms"] = frame.pop("sample_ms")
        with self.assertRaisesRegex(ValueError, "re-audit"):
            summarize(data)

    def test_full_linear_format(self):
        key = "linear.in_proj_ba.24x5120"
        for row in self.raw:
            del row["counts"]
            row["ms"] = {key: [10., 20.]}
        data = fixture()
        data["event_times"] = self.audit(False)
        self.assertEqual(summarize(data)["stream_pct"][key], 1.5)
