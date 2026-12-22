"""CPU-only synthetic tests for S73. No service or device access."""
import json
import unittest

import joint70 as j
import residual73 as r
from test_cycle71_read import events


def sample(switch=False, scale=1.):
    ranks = []
    for rank in range(4):
        e = events(scale)
        if switch and rank == 0:
            e["done"] += .1
        if switch and rank == 1:
            for i in range(2, 6):
                e[f"{i}/merge_q.end"] = e[f"{i}/merge_q.start"]
        ranks.append((e, j.c.cycle32.summarize(e)))
    return dict(n=7200, tasks=j.work(7200), ranks=ranks, slow=0)


class Residual(unittest.TestCase):
    def test_components_and_nested_cost(self):
        s = sample()
        doc = r.screen([s], 5.)
        json.dumps(doc, allow_nan=False)
        self.assertEqual(list(doc["cases"]), ["current", "183.7+0", "200+20", "220+30"])
        row = doc["cases"]["current"]
        self.assertEqual(row["projected_saving_ms"], 0.)
        # Four 0.2 ms merge_q, 3 * (2.5 - 1.1) outside FLA,
        # and (2.0 - 1.4) outside FIA. merge_norm never counted.
        for key, x in zip(r.OPTIONS, (.8, 4.2, .6, 5., 5.6)):
            opt = row["options"][key]
            self.assertAlmostEqual(opt["ceiling_ms"], x)
            self.assertAlmostEqual(opt["increment_ms"], x)
            self.assertAlmostEqual(opt["remaining_ms"], max(0., 5.-x))
            self.assertAlmostEqual(opt["required_fia_fla_pct"], 100*max(0., 5.-x)/4.7,
                                   places=6)
        self.assertIsNone(row["options"]["merge_q"]["required_pct"])
        exact = row["options"]["merge_q_gdn"]
        self.assertEqual(exact["required_pct"], 100.)
        self.assertEqual(exact["remaining_ms"], 0.)
        self.assertEqual(exact["required_fia_fla_pct"], 0.)
        self.assertAlmostEqual(row["options"]["all"]["required_pct"], 500/5.6, places=6)
        self.assertAlmostEqual(row["options"]["all"]["ceiling_with_fia_fla_ms"], 10.3)

    def test_rank_switch_and_unreachable(self):
        s = sample(switch=True)
        o = r.screen([s], .2)["cases"]["current"]["options"]["merge_q"]
        self.assertAlmostEqual(o["ceiling_ms"], .1)
        self.assertIsNone(o["required_pct"])
        self.assertAlmostEqual(o["required_fia_fla_pct"], 10/4.7, places=6)
        both = r.screen([s, sample(scale=2.)], 99.)
        q = both["cases"]["current"]["options"]["merge_q"]
        self.assertAlmostEqual(q["ceiling_ms"], (.1+1.6)/2)
        self.assertIsNone(q["required_fia_fla_pct"])

    def test_projection_independent_of_merge(self):
        s = sample()
        doc = r.screen([s], 1.)
        for k, (rate, comm) in r.CASES.items():
            ref = j.estimate(j.project([s], rate, comm))
            item = doc["cases"][k]
            self.assertAlmostEqual(item["projected_saving_ms"], ref)
            self.assertAlmostEqual(item["options"]["merge_q"]["ceiling_ms"], ref+.8)
            self.assertAlmostEqual(item["options"]["all"]["ceiling_ms"], ref+5.6)
            if k != "current":
                self.assertGreater(ref, 1.)
                self.assertEqual(item["options"]["all"]["required_pct"], 0.)

    def test_rejections(self):
        for target in (0., -1., float("nan"), True):
            with self.assertRaises(ValueError):
                r.screen([sample()], target)
        for modify in (lambda s: s["ranks"].pop(),
                       lambda s: s.update(slow=3),
                       lambda s: s["tasks"].pop(),
                       lambda s: s["ranks"][0][1].update(merge_q=0.),
                       lambda s: s["ranks"][1][1].update(fla=10.),
                       lambda s: s["ranks"][2][0].update({"3/merge_q.start": 0.})):
            s = sample()
            modify(s)
            with self.assertRaises(ValueError):
                r.screen([s], 2.)


if __name__ == "__main__":
    unittest.main()
