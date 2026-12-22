"""Offline tests for S57 compare using synthetic grades and no generated code."""
from itertools import product
import json
import unittest

import score57 as score


CASES = {"GSM8K": (0, 1), "HumanEval": (1319, 1320), "MMLU": (1483, 1484)}


def receipt(arm, correct=()):
    rows = []
    for task, ordinals in CASES.items():
        for i in ordinals:
            passed = i in correct
            protected = ("passed" if passed else "failed") if task == "HumanEval" else None
            rows.append(dict(task=task, ordinal=i, correct=passed, protected=protected,
                             length=5, finish="stop"))
    coverage = dict(resident=692, ranks=4, first_projection_rows=7680,
                    vtc_direct_calls=0, full_projection_trace=False)
    return dict(arm=arm, owner={"A": "tw57-q1a.Xk2Hmqk6", "B": "tw57-q1b.Ap3d4Mt1"}[arm],
                wave=score.s.FROZEN, requests=32, score_cases=6, output=160,
                entry=arm.lower()*64, owner_list=("c" if arm == "A" else "d")*64,
                hits=coverage if arm == "B" else None, scored=rows,
                formal=False, full=False, performance_credit=False)


class SmokeScores(unittest.TestCase):
    def test_no_baseline_correct_has_null_relative_loss(self):
        for corrected in ((), (1319,), (1319, 1320)):
            with self.subTest(corrected=corrected):
                result = score.compare(receipt("A"), receipt("B", corrected))
                row = json.loads(json.dumps(result, allow_nan=False))["tasks"]["HumanEval"]
                self.assertIsNone(row["relative_loss_pct"])
                self.assertEqual(row["loss_pp"], -50 * len(corrected))
                self.assertTrue(result["all_tasks_preserved"])
                self.assertTrue(result["smoke_only"])
                for key in ("formal", "lossless", "full"):
                    self.assertIs(result[key], False)

    def test_equal_totals_do_not_erase_regressions(self):
        a = receipt("A", [0, 1320, 1483])
        b = receipt("B", [1, 1319, 1483])
        b["scored"].reverse()
        result = score.compare(a, b)
        self.assertFalse(result["all_tasks_preserved"])
        for task, lost in (("GSM8K", [0]), ("HumanEval", [1320]), ("MMLU", [])):
            with self.subTest(task=task):
                row = result["tasks"][task]
                self.assertEqual(row["correct"], [1, 1])
                self.assertEqual((row["loss_pp"], row["relative_loss_pct"]), (0, 0))
                self.assertEqual(row["right_to_wrong"], lost)
                self.assertIs(row["non_regression"], not lost)

    def test_gain_in_one_task_cannot_cover_loss_in_another(self):
        result = score.compare(receipt("A", [0]), receipt("B", [1483, 1484]))
        self.assertEqual(result["tasks"]["GSM8K"]["right_to_wrong"], [0])
        self.assertEqual(result["tasks"]["MMLU"]["loss_pp"], -100)
        self.assertFalse(result["all_tasks_preserved"])

    def test_all_two_case_transitions_in_each_task(self):
        for task, (first, last) in CASES.items():
            outcomes = (set(), {first}, {last}, {first, last})
            for old, new in product(outcomes, repeat=2):
                with self.subTest(task=task, old=old, new=new):
                    a, b = receipt("A", old), receipt("B", new)
                    a["scored"].reverse()
                    result = score.compare(a, b)
                    self.assertEqual(set(result["tasks"]), set(CASES))
                    row = result["tasks"][task]
                    self.assertEqual(row["n"], 2)
                    self.assertEqual(row["correct"], [len(old), len(new)])
                    self.assertEqual(row["loss_pp"], 50 * (len(old) - len(new)))
                    relative = 100 * (1 - len(new) / len(old)) if old else None
                    self.assertEqual(row["relative_loss_pct"], relative)
                    self.assertEqual(row["right_to_wrong"], sorted(old - new))
                    self.assertIs(row["non_regression"], old <= new)
                    self.assertIs(result["all_tasks_preserved"], old <= new)

    def test_wrong_arm_owner_wave_or_scope(self):
        a, b = receipt("A"), receipt("B")
        with self.assertRaises(ValueError):
            score.compare(b, a)
        for arm, other in (("A", b), ("B", a)):
            for change in (dict(arm=other["arm"]), dict(owner=other["owner"]),
                           dict(owner="unrelated.Abcde123"), dict(wave="changed"),
                           dict(requests=31), dict(score_cases=5)):
                with self.subTest(arm=arm, change=change), self.assertRaises(ValueError):
                    score.compare(dict(a, **change) if arm == "A" else a,
                                  dict(b, **change) if arm == "B" else b)
        with self.assertRaises(ValueError):
            score.compare(dict(a, wave="stale"), dict(b, wave="stale"))

    def test_wrong_treatment(self):
        a, b = receipt("A"), receipt("B")
        with self.assertRaises(ValueError):
            score.compare(dict(a, hits=b["hits"]), b)
        for change in (dict(resident=691), dict(ranks=3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                score.compare(a, dict(b, hits=dict(b["hits"], **change)))

    def test_missing_grade_fields_are_never_counted_as_wrong_or_skipped(self):
        for arm, field in product(("A", "B"), ("task", "ordinal", "correct")):
            with self.subTest(arm=arm, field=field):
                a, b = receipt("A"), receipt("B")
                del (a if arm == "A" else b)["scored"][0][field]
                with self.assertRaises((ValueError, KeyError)):
                    score.compare(a, b)

    def test_missing_extra_duplicate_or_invalid_rows(self):
        for arm in ("A", "B"):
            def reject(rows):
                a, b = receipt("A"), receipt("B")
                (a if arm == "A" else b)["scored"] = rows
                with self.assertRaises(ValueError):
                    score.compare(a, b)
            rows = receipt(arm)["scored"]
            for name, invalid in (("missing", rows[:-1]),
                                  ("extra", rows + [dict(rows[0], task="unknown", ordinal=4000)]),
                                  ("duplicate", rows[:1] + rows[:1] + rows[2:]),
                                  ("unknown", [dict(rows[0], task="unknown")] + rows[1:]),
                                  ("changed", [dict(rows[0], ordinal=2)] + rows[1:])):
                with self.subTest(arm=arm, fault=name):
                    reject(invalid)
            for bad in (0, 1, None, "false"):
                with self.subTest(arm=arm, grade=bad):
                    reject([dict(rows[0], correct=bad)] + rows[1:])
            for bad in (False, 0.0, "0"):
                with self.subTest(arm=arm, ordinal=bad):
                    reject([dict(rows[0], ordinal=bad)] + rows[1:])

    def test_two_matching_but_unfrozen_case_sets(self):
        for index in range(6):
            with self.subTest(index=index):
                a, b = receipt("A"), receipt("B")
                for side in (a, b):
                    side["scored"][index]["ordinal"] = 4000
                with self.assertRaises(ValueError):
                    score.compare(a, b)
        a, b = receipt("A"), receipt("B")
        for side in (a, b):
            rows = side["scored"]
            rows[0]["ordinal"], rows[2]["ordinal"] = rows[2]["ordinal"], rows[0]["ordinal"]
        with self.assertRaises(ValueError):
            score.compare(a, b)


if __name__ == "__main__":
    unittest.main()
