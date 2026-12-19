"""Regression tests for the four-rank lean replay audit, no NPU required."""
from copy import deepcopy
import unittest
import lean_probe as p


class ReplayGate(unittest.TestCase):
    def setUp(self):
        self.geometry = (17, 3, 7184)
        self.workers = []
        for rank in range(4):
            w = dict(step=17, layer=3, rows=7184, cut=3600, complete=True, trace={}, samples=[])
            for i in range(p.N):
                values = {a: dict(ms=100 if i < p.runner.WARM else rank + j + 1,
                                  peak=(rank+1)*100+j, base=1, failed=[])
                          for j,a in enumerate(p.ARMS)}
                w["samples"].append(dict(order=p.sequence(i), values=values))
            self.workers.append(w)

    def test_slowest_rank_and_warmup(self):
        result = p.summarize(self.geometry, self.workers)
        self.assertEqual(result["arms"]["select"]["peak_bytes"], 402)
        self.assertEqual(result["arms"]["select"]["median_ms"], 6)
        self.assertEqual(result["arms"]["copy"]["paired_ms_saved"], -2)
        self.assertEqual(result["arms"]["native"]["wins"], 8)
        for pos in range(4):
            arms = [p.sequence(i)[pos] for i in range(p.runner.WARM, p.N)]
            self.assertTrue(all(arms.count(a)==2 for a in p.ARMS))

    def test_one_rank_or_sample_invalidates_whole_run(self):
        for invalid in ("rank", "finite", "failed", "geometry", "order", "incomplete", "peak"):
            with self.subTest(invalid=invalid):
                ranks = deepcopy(self.workers)
                w = ranks[3]
                row = w["samples"][-1]
                sample = row["values"]["copy"]
                if invalid == "rank":
                    ranks.pop()
                elif invalid == "finite":
                    sample["ms"] = float("nan")
                elif invalid == "failed":
                    w["samples"][0]["values"]["native"]["failed"] = ["q"]
                elif invalid == "geometry":
                    w["rows"] += 1
                elif invalid == "order":
                    row["order"] = row["order"][::-1]
                elif invalid == "incomplete":
                    w["samples"].pop()
                else:
                    sample["peak"] = 0
                with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                    p.summarize(self.geometry,ranks)


if __name__ == "__main__":
    unittest.main()
