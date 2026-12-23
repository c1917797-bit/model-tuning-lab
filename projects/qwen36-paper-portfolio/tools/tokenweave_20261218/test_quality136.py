"""Offline S136 tests. No model, original cases, or code execution needed."""
import unittest
from types import SimpleNamespace
import quality136 as q
import score136 as a
import smoke57 as s


def side(arm, passed=()):
    items = [dict(ordinal=i, task=s.SCORED[j//2], correct=i in passed)
             for j, i in enumerate(q.ORDINALS)]
    hits = dict(ranks=4, resident=692, first_projection_rows=7680, vtc_direct_calls=0)
    return dict(arm=arm, wave=a.WAVE, requests=32, score_cases=6, scored=items,
                hits=hits if arm == "B" else None, owner="tw136-q1"+arm.lower()+".unique")


class TestQuality(unittest.TestCase):
    def test_select_by_length_only(self):
        rows = [dict(ordinal=i, prompt_tokens=1, task="MMLU") for i in range(15525)]
        rows[4787]["prompt_tokens"] = 75181-25
        self.assertEqual(list(range(4787, 4813)), [r["ordinal"] for r in q.longest(rows)])
        rows[4788]["prompt_tokens"] += 1
        with self.assertRaises(ValueError):
            q.longest(rows)

    def test_rollback(self):
        old = s.FROZEN
        with self.assertRaises(RuntimeError):
            with q.wave(SimpleNamespace(wave=a.WAVE)):
                self.assertEqual(s.FROZEN, a.WAVE)
                raise RuntimeError("interrupted")
        self.assertEqual(s.FROZEN, old)

    def test_no_promotion(self):
        v = a.compare(side("A"), side("B"))
        self.assertIsNone(v["tasks"]["MMLU"]["relative_loss_pct"])
        self.assertTrue(v["projection_observed"])
        for k in ("full", "formal", "lossless", "direct_observed", "scored_case_path_attribution"):
            self.assertFalse(v[k])

    def test_lost(self):
        v = a.compare(side("A", [0]), side("B", [1]))
        self.assertEqual(v["tasks"]["GSM8K"]["right_to_wrong"], [0])
        self.assertFalse(v["all_tasks_preserved"])

    def test_reject(self):
        for key, value in (("wave", s.FROZEN), ("arm", "A"), ("owner", "tw57-q1b.wrong"),
                           ("requests", 31), ("score_cases", 5)):
            with self.assertRaises(ValueError):
                a.compare(side("A"), dict(side("B"), **{key: value}))
        for key, value in (("task", "MMLU"), ("ordinal", 1), ("correct", 1)):
            b = side("B")
            b["scored"][0][key] = value
            with self.assertRaises(ValueError):
                a.compare(side("A"), b)


if __name__ == "__main__":
    unittest.main()
