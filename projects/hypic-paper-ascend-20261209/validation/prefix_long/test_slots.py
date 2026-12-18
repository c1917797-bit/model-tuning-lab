from unittest import TestCase
from audit_slots import compare_rows, summarize


def run(reverse=False):
    cases = {}
    for phase in ("first","second"):
        for i in range(8):
            slot = 7-i if reverse else i
            cases[f"{phase}-{i}"] = dict(q=i, ids=[2,4,5], finish="length",
                steps=[(1, [None], 0), (2, [None]*8, slot), (3, [None]*8, slot)],
                top={2:(str(slot),)})
    return cases


class Slots(TestCase):
    def test_grouping(self):
        counts = summarize(run(),run(True))["counts"]
        self.assertEqual(counts,[dict(same=False, same_logits=False, exact=True, count=16),
                                 dict(same=True, same_logits=True, exact=True, count=16)])

    def test_change_after_first_decode(self):
        left,right = run(),run()
        right["first-6"]["steps"][-1] = (3,[None]*7,4)
        right["first-6"]["ids"][-1] = 8
        report = compare_rows(left,right,"first","first")[6]
        self.assertEqual(report["first_shape_or_slot_change"],[3,(8,6),(7,4)])
        self.assertTrue(report["same_logits"])
        self.assertFalse(report["exact"])
