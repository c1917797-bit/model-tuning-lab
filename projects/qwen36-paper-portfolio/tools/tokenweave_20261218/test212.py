import unittest

from read212 import fixed_streams


def fixture(ab,ac,bc):
    def pair(values):
        return dict(exact=32-len(values),changes=[dict(key=k) for k in values])
    return dict(comparisons={"A1-A2":pair(ab),"A1-A3":pair(ac),"A2-A3":pair(bc)},
                per_request=dict(variable_native=sorted(set(ab+ac+bc))))


class FixedTest(unittest.TestCase):
    def test_equal(self):
        self.assertEqual(fixed_streams(fixture([],[],[]))["max_exact_if_fixed"],96)

    def test_two_and_three(self):
        row=fixed_streams(fixture([1,2],[1,2],[2]))
        self.assertEqual((row["one"],row["two"],row["three"]),(30,1,1))
        self.assertEqual(row["max_exact_if_fixed"],93)

    def test_inconsistent(self):
        for f in (fixture([1],[],[]),fixture([1,1],[1],[])):
            with self.assertRaises(ValueError):
                fixed_streams(f)
