"""Exercise the independent answer-format check without a model or dataset."""
import unittest
from unittest.mock import patch
from hashlib import sha256
from longbench_answer_check import BASE, INPUTS, check, original_requests, summarize, loss


def run(k):
    m = {32:392, 64:321}[k]
    rows = []
    for i in range(503):
        r = dict(id=str(i), number=i+1, n=k*1024-int(i >= m), group="target" if i < m else "short")
        r["request_sha256"] = sha256(f"fixture-{k}-{i}".encode()).hexdigest()
        for arm in "AB":
            r[arm] = dict(grade="T", pred="C", finish="stop", completion_tokens=8)
        rows.append(r)
    q = dict(paired_items=rows, complete=True)
    for label, n in (("all",503), ("target",m)):
        q[label] = {a:dict(correct=n, unparsed=0, length_finish=0) for a in "AB"}
    return dict(profile=k, quality=q)


class OriginalProtocol(unittest.TestCase):
    def test_unrelated_rows_cannot_claim_public_identity(self):
        data = run(32)
        data["template_sha256"] = BASE
        with self.assertRaises(ValueError):
            check(data)


class AnswerChecks(unittest.TestCase):
    def setUp(self):
        # Exercise the real check without storing any dataset examples here.
        fixtures = {k:original_requests(run(k)["quality"]["paired_items"]) for k in INPUTS}
        self.enterContext(patch.dict(INPUTS, fixtures))

    def test_same_rewrite_on_both_arms_is_not_a_fix(self):
        for k in (32, 64):
            data = run(k)
            rows = data["quality"]["paired_items"]
            rows.reverse()
            self.assertTrue(check(data)["answer_checks_ok"])
            rows[0]["request_sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "original 0shot"):
                check(data)

    def test_conflicting_or_missing_provenance(self):
        for key in ("source_sha256", "template_sha256"):
            for where in ("root", "quality"):
                data = run(32)
                (data if where == "root" else data["quality"])[key] = "0"*64
                with self.assertRaises(ValueError):
                    check(data)
        data = run(64)
        del data["quality"]["paired_items"][0]["request_sha256"]
        with self.assertRaises(ValueError):
            check(data)

    def test_hiding_a_regression_by_swapping_lengths(self):
        data = run(32)
        rows = data["quality"]["paired_items"]
        for key in ("n", "group"):
            rows[0][key], rows[-1][key] = rows[-1][key], rows[0][key]
        with self.assertRaises(ValueError):
            check(data)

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
