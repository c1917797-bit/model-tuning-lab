"""Compare the two-pass scan to a direct cross-request enumeration."""
import random
import unittest

from audit_hypic_opportunity import opportunities


class ScanTest(unittest.TestCase):
    def test_exact(self):
        rng = random.Random(61)
        for width in range(1, 8):
            for _ in range(25):
                rows = [[1, 0, 0]+[rng.randrange(3) for _ in range(6)] for i in range(5)]
                result = opportunities(rows, warmups=2, apc=2, shared=3, width=width)
                for shifted, key in enumerate(("any_offset", "different_offset")):
                    counts = []
                    for i in range(2, 5):
                        covered = set()
                        for j in range(5):
                            if i == j:
                                continue
                            for a in range(10-width):
                                for b in range(10-width):
                                    if (a != b or not shifted) and rows[i][a:a+width] == rows[j][b:b+width]:
                                        covered.update(range(max(a, 2), a+width))
                        counts.append(covered)
                    self.assertEqual(result[key], dict(
                        requests_with_match=sum(bool(c) for c in counts),
                        rows=sum(map(len, counts)),
                        beyond_shared_prefix=sum(len(c-{2}) for c in counts),
                        max_union_in_one_request=max(map(len, counts))))


if __name__ == "__main__":
    unittest.main()
