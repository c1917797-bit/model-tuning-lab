"""Exercise the independent answer-format check without a model or dataset."""
import unittest
from longbench_answer_check import check, one_line, summarize, loss


def run(k):
    m = {32:392, 64:321}[k]
    rows = []
    for i in range(503):
        r = dict(id=str(i), number=i+1, n=k*1024-int(i >= m), group="target" if i < m else "short")
        for arm in "AB":
            r[arm] = dict(grade="T", pred="C", finish="stop", completion_tokens=8)
        rows.append(r)
    q = dict(paired_items=rows, complete=True)
    for label, n in (("all",503), ("target",m)):
        q[label] = {a:dict(correct=n, unparsed=0, length_finish=0) for a in "AB"}
    return dict(profile=k, quality=q)


class AnswerChecks(unittest.TestCase):
    def test_refuse_arbitrary_template(self):
        with self.assertRaises(ValueError):
            one_line(b"wrong")

    def test_coverage_counts_completed_parses_not_just_any_parse(self):
        rows = run(32)["quality"]["paired_items"]
        for r in rows[:5]:
            r["A"].update(finish="length", completion_tokens=128)
        self.assertTrue(summarize(rows, "A")["coverage_ok"])
        rows[5]["A"].update(grade="U", pred=None)
        result = summarize(rows, "A")
        self.assertEqual((503, 502, 5, 497), tuple(result[k] for k in ("n", "correct", "cut", "complete_parsed")))
        self.assertFalse(result["coverage_ok"])

    def test_target_cannot_hide_behind_total(self):
        for k in (32, 64):
            data = run(k)
            self.assertTrue(check(data)["answer_checks_ok"])
            q = data["quality"]
            for row in q["paired_items"][:4]:
                row["A"].update(finish="length", completion_tokens=128)
            for label in ("all", "target"):
                q[label]["A"]["length_finish"] = 4
            result = check(data)
            self.assertTrue(result["all"]["coverage_ok"])
            self.assertFalse(result["target"]["coverage_ok"])
            self.assertFalse(result["answer_checks_ok"])

    def test_strict_relative_limit(self):
        self.assertFalse(loss(100, 99, 503)["score_ok"])
        self.assertFalse(loss(67, 66, 503)["score_ok"])
        self.assertFalse(loss(0, 0, 503)["score_ok"])
        self.assertTrue(loss(101, 100, 503)["score_ok"])
        self.assertTrue(loss(85, 86, 503)["score_ok"])
        self.assertAlmostEqual(loss(67, 66, 503)["accuracy_delta_pp"], -100/503)

    def test_one_lost_answer(self):
        q = run(64)
        q["quality"]["paired_items"][-1]["B"]["grade"] = "F"
        with self.assertRaises(ValueError):
            check(q)
        q["quality"]["all"]["B"]["correct"] -= 1
        self.assertTrue(check(q)["answer_checks_ok"])
        self.assertFalse(check(q)["all"]["old_nondecreasing"])
        self.assertEqual(check(q)["all"]["regressed"], [503])
        for r in q["quality"]["paired_items"][-5:-1]:
            r["B"]["grade"] = "F"
        q["quality"]["all"]["B"]["correct"] -= 4
        self.assertTrue(check(q)["answer_checks_ok"])
        q["quality"]["paired_items"][-6]["B"]["grade"] = "F"
        q["quality"]["all"]["B"]["correct"] -= 1
        self.assertFalse(check(q)["answer_checks_ok"])

    def test_bad_inventory(self):
        data = run(32)
        rows = data["quality"]["paired_items"]
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            check(data)


if __name__ == "__main__":
    unittest.main()
