"""CPU-only synthetic tests for S91. No service, device, model or raw evidence."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cross91 as review
import test_cross67 as prior
import trace63 as trace


class Compare(unittest.TestCase):
    def setUp(self):
        self.arms = [prior.fixture() for _ in range(5)]
        self.n = len(self.arms[0].layout)

    def report(self):
        data = review.compare(trace, self.arms, self.n)
        self.assertEqual(len(data["pairs"]), 10)
        self.assertEqual(data["compared_per_pair"], self.n * 128 * 4)
        self.assertFalse(any(data[k] for k in review.FLAGS))
        self.assertNotRegex(review.encoded(data).decode(), "[a-f0-9]{64}")
        return data

    def test_equal_counts_can_hide_different_positions(self):
        prior.alter(self.arms[1], (806, 46, "ssm"), [3])
        prior.alter(self.arms[4], (805, 46, "ssm"), [3])
        data = self.report()
        x = data["pairs"]
        self.assertEqual(x["A60_B62"]["by_kind"], x["A60_B79"]["by_kind"])
        self.assertEqual(x["B62_B79"]["by_kind"], {"ssm": 2})
        self.assertEqual(x["B62_B79"]["by_step"], {805: 1, 806: 1})
        self.assertEqual([e["partition"] for e in data["early"]], ["AAAAB", "ABAAA"])
        self.assertEqual(data["windows"]["pre822"]["single_against_four"], {"B62": 1, "B79": 1})

    def test_anchor_outlier_and_late_drift(self):
        for code in prior.x.EARLY:
            prior.alter(self.arms[0], code, [0])
        for i in [1, 4]:
            for code in prior.x.PIVOT:
                prior.alter(self.arms[i], code, range(4))
            for row in self.arms[i].focus[494:]:
                row.update(hidden="a"*64, logits="d"*64)
        prior.alter(self.arms[3], (833, 0, "conv"), [1])
        data = self.report()
        w = data["windows"]
        self.assertEqual(w["pre822"]["single_against_four"], {"A60": 3})
        self.assertEqual(w["822_831"]["partitions"], {"ABAAB": 16})
        self.assertEqual(w["822_831"]["single_against_four"], {})
        self.assertEqual(w["post831"]["partitions"], {"AAABA": 1})
        self.assertEqual(data["request20_partitions"]["hidden"]["ABAAB"], list(range(495, 513)))
        a, b = data["pairs"]["A60_B79"], data["pairs"]["B62_B79"]
        self.assertEqual(a["by_kind"], dict(ssm=7, conv=4, k=4, v=4))
        self.assertEqual(a["first"]["partition"], "ABBBB")
        self.assertEqual(a["first_822"]["layer"], 12)
        self.assertEqual(a["focus"]["logits"], dict(count=18, first=495))
        self.assertEqual(b["by_kind"], {})
        self.assertIsNone(b["first"])
        self.assertEqual(b["focus"]["hidden"]["count"], 0)

    def test_first_is_layer_then_rank(self):
        prior.alter(self.arms[4], (805, 58, "ssm"), [0])
        prior.alter(self.arms[4], (805, 3, "v"), [2, 1])
        prior.alter(self.arms[4], (805, 3, "k"), [3])
        result = self.report()["pairs"]["A60_B79"]
        self.assertEqual(result["first"], dict(step=805, layer=3, field="k",
                                               rank=3, partition="AAAAB"))
        self.assertEqual(result["by_step"], {805: 4})

    def test_five_distinct_groups(self):
        for i, a in enumerate(self.arms):
            pt = a.ranks[0][821]
            a.ranks[0][821] = pt._replace(states=bytes([i])+pt.states[1:])
            a.focus[505]["top"] = str(i)*64
        data = self.report()
        self.assertEqual(data["windows"]["822_831"]["partitions"], {"ABCDE": 1})
        self.assertEqual(data["request20_partitions"], {"top": {"ABCDE": [506]}})
        self.assertIsNone(review.odd("ABCDE"))

    def test_refuse_missing_or_reused_arm(self):
        for arms in (self.arms[:4], [self.arms[0]]*5):
            with self.assertRaises(ValueError):
                review.compare(trace, arms, self.n)
        with self.assertRaises(ValueError):
            review.compare(trace, self.arms)

    def test_refuse_any_trajectory_stop(self):
        for field in ("drafts", "outputs", "layout", "metadata", "truncated"):
            a = prior.fixture()
            self.arms[4] = a
            if field == "metadata":
                a.ranks[3][821] = a.ranks[3][821]._replace(mode="FULL")
            elif field == "truncated":
                a.ranks[3][821] = a.ranks[3][821]._replace(states=b"")
            else:
                getattr(a, field)[821] = 4
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.report()

    def test_refuse_detached_focus_slot(self):
        self.arms[4].focus[499]["slot"] = 2
        with self.assertRaises(ValueError):
            self.report()

    def test_verifies_independent_counts(self):
        with patch.object(trace, "differences", return_value=(None, None,
                {"conv": {"changed_rank_layer_hashes": 1}})), self.assertRaises(ValueError):
            self.report()


class Guard(unittest.TestCase):
    def test_write_guard(self):
        review.read_only("open", ("data", "rb", os.O_RDONLY))
        for flags in (os.O_WRONLY, os.O_APPEND, os.O_TRUNC, os.O_RDWR, os.O_CREAT):
            with self.assertRaises(PermissionError):
                review.read_only("open", ("data", None, flags))
        with self.assertRaises(PermissionError):
            review.read_only("os.mkdir", ())

    def test_isolated_render_and_relative_cleanup(self):
        private = Path.cwd().resolve()/"scratch"
        site = private/"temporary"/"site"
        review.read_only("os.mkdir", (str(site), 448, -1), private)
        review.read_only("open", (str(site/"a.py"), "xb", os.O_CREAT), private)
        with patch.object(os, "readlink", return_value=str(site)) as reader:
            review.read_only("os.remove", ("a.py", 21), private)
            reader.assert_any_call("/proc/self/fd/21")
        review.read_only("os.rmdir", (str(private), -1), private)
        for unsafe in (private.parent/"receipt", private.parent/"scratch2"/"data",
                       private/".."/"old"):
            with self.assertRaises(PermissionError):
                review.read_only("open", (str(unsafe), "wb", os.O_WRONLY), private)
        with patch.object(os, "readlink", return_value=str(private.parent)):
            with self.assertRaises(PermissionError):
                review.read_only("os.remove", ("receipt", 21), private)

    def test_no_private_payloads(self):
        def bad(_):
            print("request contents")
            raise RuntimeError("private reason")
        for runner in (bad, lambda _: dict(digest="a"*64)):
            output = StringIO()
            with patch.object(review, "review", side_effect=runner), \
                 patch.object(sys, "argv", ["cross91", "."]), redirect_stdout(output):
                self.assertEqual(review.main(), 1)
            self.assertFalse(json.loads(output.getvalue())["complete"])
            self.assertNotIn("request contents", output.getvalue())
            self.assertNotIn("private reason", output.getvalue())
            self.assertNotIn("a"*64, output.getvalue())

    def test_summary_seal_drift(self):
        with patch.object(review, "PINS", {"missing": "0"*64}), \
             patch.object(review, "read", return_value=b"changed"), self.assertRaises(ValueError):
            review.seals(Path("."))


if __name__ == "__main__":
    unittest.main()
