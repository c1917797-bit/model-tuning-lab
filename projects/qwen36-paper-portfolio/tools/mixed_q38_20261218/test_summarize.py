import unittest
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
