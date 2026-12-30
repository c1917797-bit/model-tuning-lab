"""Chronological replay only. All review dates and clocks below are fixtures."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_rewrite_history_cases import (
    budget,
    build,
    digest,
    history,
    paid,
    priced,
    signed,
    variant,
)

with patch.object(sys, "path", [str(paid.ROOT / "scripts"), *sys.path]):
    import switch_rewrite_cutoff as cutoff


DAY = "2024-03-01"
TODAY = "2024-03-02"


def dated(record, observed="2024-02-28", reviewed="2024-02-29"):
    entry = signed(record)
    review = entry["review"]
    review.update(observed_on=observed, reviewed_on=reviewed)
    entry["review_sha256"] = digest(review)
    return entry


class ReviewWindow(unittest.TestCase):
    def test_strictly_visible_reviews_group_by_clock_with_no_legacy_guess(self):
        a, b = digest("local"), digest("other")
        # Isolate the time join. Actual claim checks run on the private book.
        prior = [dated(dict(clock_sha256=a, released_ns=end)) for end in (60, 200, 150)]
        prior.extend(
            [
                dated(dict(clock_sha256=b, released_ns=900)),
                dated(dict(charged_ns=1000000)),
                dated(dict(clock_sha256=a, released_ns=500), reviewed=DAY),
            ]
        )
        floors = cutoff.releases(cutoff.visible(prior, before=DAY))
        self.assertEqual(floors, {a: 200, b: 900})
        for purpose in ("screen", "screen_failure", "benchmark", "failure"):
            lease = dict(purpose=purpose, start_ns=199)
            with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
                cutoff.check_starts(floors, [lease], clock=a)
            cutoff.check_starts(floors, [dict(lease, start_ns=200)], clock=a)
            cutoff.check_starts(floors, [lease], clock=digest("external"))
        cutoff.check_starts(floors, [dict(purpose="diagnostic", start_ns=1)], clock=a)

    def test_strict_window_and_private_passthrough(self):
        record = {"scope": "fixture"}
        visible = dated(record, "2024-02-29")
        # A separate quality validator owns the contents of the optional original.
        visible["quality"] = {"private": True}
        visible["review"]["quality_rejection_sha256"] = digest(visible["quality"])
        visible["review_sha256"] = digest(visible["review"])
        invisible = [
            signed(record),
            dated(record, reviewed=DAY),
            dated(record, DAY, DAY),
            dated(record, DAY, TODAY),
        ]
        mixed = [*invisible[:2], visible, *invisible[2:]]
        original = deepcopy(mixed)
        self.assertEqual(cutoff.visible(mixed, before=DAY, today=TODAY), [visible])
        self.assertEqual(mixed, original)
        self.assertIsNone(cutoff.visible(invisible, before=DAY, today=TODAY))
        self.assertIsNone(cutoff.visible(None, before=DAY, today=TODAY))
        self.assertEqual(cutoff.visible(mixed, today=TODAY), mixed)
        for item in invisible:
            with self.assertRaisesRegex(ValueError, "historical holdout"):
                cutoff.require_visible([visible, item], before=DAY, today=TODAY)
        cutoff.require_visible([visible], before=DAY, today=TODAY)

    def test_legacy_or_complete_canonical_dates_only(self):
        entry = dated({})
        review = entry["review"]
        self.assertEqual(cutoff.validate(review), "2024-02-29")
        self.assertIsNone(cutoff.validate(signed({})["review"]))
        for field in ("observed_on", "reviewed_on"):
            shortened = dict(review)
            del shortened[field]
            with self.assertRaises(ValueError):
                cutoff.validate(shortened)
            for value in (
                None,
                False,
                20240229,
                "20240229",
                "2024-2-29",
                "2023-02-29",
                "2024-02-29T00:00:00",
                "2024-W09-4",
                " 2024-02-29",
            ):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    cutoff.validate(dict(review, **{field: value}))
        with self.assertRaises(ValueError):
            cutoff.validate(dict(review, observed_on=DAY))
        with self.assertRaises(ValueError):
            cutoff.validate(dict(review, extra=0))
        with self.assertRaises(ValueError):
            cutoff.visible(None, before="2024-02-30", today=TODAY)
        with self.assertRaises(ValueError):
            cutoff.visible([], before=DAY, today=TODAY)

    def test_future_and_modified_pins_are_not_accepted(self):
        future = dated({"scope": "fixture"}, reviewed="2024-03-03")
        with self.assertRaises(ValueError):
            cutoff.visible([future], today=TODAY)
        self.assertIsNone(cutoff.visible([future], before=DAY, today=TODAY))
        for field in ("review", "observation", "review_sha256"):
            entry = deepcopy(future)
            if field == "review":
                entry[field]["reviewed_on"] = "2024-02-29"
            elif field == "observation":
                entry[field]["scope"] = "offline_engine"
            else:
                entry[field] = digest("unrelated")
            with self.subTest(field=field), self.assertRaises(ValueError):
                cutoff.visible([entry], before=DAY, today=TODAY)


class FrozenBook(unittest.TestCase):
    """Replay the existing synthetic worker traces without using service labels."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        plan, chain, bill = build(cls.root)
        _, cls.record = history.observe(
            plan, *chain[2:], prior=chain[0], prior_coverage=chain[1], accounting=bill
        )
        cls.entries = [priced(plan), priced(variant(plan, chunk=3072))]

    def replay(self, book):
        f = paid.fixtures.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        case = deepcopy(self.entries[0]["plan"]["preflight"]["profiles"]["new"])
        case["workloads"] = f.case["workloads"]
        case["space"]["prefill_chunk"] = [2048, 4096, 3072]
        case["price"] = dict(prefill_tps=10000, decode_tps=5000, setup_s=1, card_seconds=1000000)
        case[budget.PIN] = digest(book)
        f.policy.update(case_sha256=digest(case))
        return paid.rank.plan(
            case,
            paid.switch_space.enumerate_space(case),
            f.profile,
            f.policy,
            root=f.root,
            before=DAY,
            rewrite_reserves=book,
        )["decision"]

    def test_invisible_reviews_do_not_change_any_commitment(self):
        known = dated(self.record)
        # Same proofs and dispositions are deliberate. Visibility must precede
        # candidate filtering, duplicate checks and the count of eligible rows.
        hidden = [dated(self.record, reviewed=DAY), signed(self.record)]
        plain = budget.book(self.entries)
        no_prior = budget.book(self.entries, reviews=hidden, before=DAY)
        self.assertEqual(digest(no_prior), digest(plain))
        self.assertNotIn("reviews", no_prior)
        baseline = self.replay(plain)
        self.assertEqual(digest(self.replay(no_prior)), digest(baseline))
        past = budget.book(self.entries, reviews=[known], before=DAY)
        mixed = budget.book(self.entries, reviews=[*hidden, known], before=DAY)
        self.assertEqual(digest(mixed), digest(past))
        after = self.replay(mixed)
        self.assertEqual(digest(after), digest(self.replay(past)))
        self.assertIn(baseline["request"]["candidate"], after["held"])
        self.assertNotEqual(baseline["request"]["candidate"], after["request"]["candidate"])
        with self.assertRaisesRegex(ValueError, "historical holdout"):
            self.replay(budget.book(self.entries, reviews=[hidden[0]]))
        with self.assertRaises(ValueError):
            budget.book(self.entries, reviews=[known, known], before=DAY)

    def test_cli_build_omits_same_day_evidence_before_hashing(self):
        item = self.entries[0]
        future = dated(self.record, reviewed=DAY)
        target = self.root / "private-reserves.json"

        def private(name, value):
            path = self.root / name
            path.write_text(json.dumps(value), encoding="utf-8")
            return str(path)

        with redirect_stdout(StringIO()) as out:
            paid.joint.main(
                [
                    "rewrite",
                    "reserves",
                    "--before",
                    DAY,
                    "--entry",
                    private("plan", item["plan"]),
                    private("price", item["price"]),
                    "--history",
                    private("record", self.record),
                    private("review", future["review"]),
                    future["review_sha256"],
                    "--out",
                    str(target),
                ]
            )
        expected = digest(budget.book([item]))
        self.assertEqual(expected, digest(paid.q._load(target)))
        self.assertEqual(expected, json.loads(out.getvalue())[budget.PIN])
        self.assertNotIn(future["review_sha256"], out.getvalue())
