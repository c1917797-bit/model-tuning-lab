import unittest

from sensitivity339 import bound


class SensitivityTests(unittest.TestCase):
    def data(self):
        parts = [dict(native=dict(explicit_final=102), candidate=dict(explicit_final=100),
                      groups=dict(unchanged_response=99, changed_same_explicit=2))]
        summary = dict(count=106, diagnostic=dict(correct=[100, 100], lost=[1]),
                       diagnostic_ordinals=dict(explicit_loss=[1], explicit_gain=[2],
                                                unresolved=[3], both_length=[4], both_wrong=[5]),
                       changed_both_first_missing=3)
        return parts, summary

    def test_unresolved_as_possible_losses_and_no_credit_for_wins(self):
        value = bound(*self.data())
        self.assertEqual(value["gross_upper_pct"], 3.0)
        self.assertEqual(value["further_possible_losses"], 2)

    def test_one_percent_does_not_pass(self):
        parts, row = self.data()
        row["diagnostic_ordinals"] = dict(explicit_loss=[1], explicit_gain=[2], both_wrong=[3, 4, 5])
        self.assertFalse(bound(parts, row)["gross_upper_below_one_percent"])

    def test_no_double_count(self):
        parts, row = self.data()
        row["diagnostic_ordinals"]["both_length"] = [3]
        with self.assertRaises(ValueError):
            bound(parts, row)

    def test_no_missing_or_novel_categories(self):
        parts, row = self.data()
        row["diagnostic_ordinals"].pop("unresolved")
        with self.assertRaises(ValueError):
            bound(parts, row)
        row["diagnostic_ordinals"]["other"] = [3]
        with self.assertRaises(ValueError):
            bound(parts, row)


if __name__ == "__main__":
    unittest.main()
