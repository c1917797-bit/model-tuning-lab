"""Prevent crossing deployments, admission histories or output metadata."""
import unittest

from overlay360 import assess, diff, same_prefill
from test_frontier358 import chunk, frame


class Overlay(unittest.TestCase):
    def test_native_incomplete(self):
        prompts = [[3]*200,[4]*201,[5]*203]
        first = 1,200,0,0
        a = frame(first, (1,201,1,2))
        b = frame((2,401,0,0), (1,203,2,4))
        c = frame(first, (2,404,1,2))
        self.assertEqual(assess(prompts,[set(),set()],a,b,c,chunk),
                         ("short/multi/full", (2,404,1,2)))
        self.assertFalse(same_prefill(a,c))
        with self.assertRaises(ValueError):
            assess(prompts,[set(),{(1,)}],a,b,c,chunk)
        with self.assertRaises(ValueError):
            assess(prompts,[set(),set()],a,b,(16,*c[1:]),chunk)
        with self.assertRaises(ValueError):
            assess(prompts,[set(),set()],a,b,frame(first,(2,403,1,2)),chunk)

    def test_diff_includes_end_checks(self):
        one, two = ([3],"A","stop",None), ([4],"B","stop",None)
        self.assertEqual(diff(23,[one,two],[one,one]), {24})
        with self.assertRaises(ValueError):
            diff(23,[one],[([3],"A","length",None)])
        with self.assertRaises(ValueError):
            diff(23,[one,two],[one])

    def test_apc_and_later_prefill(self):
        a = frame((1,201,0,0),(2,399,1,2))
        b = frame((1,201,0,0),(2,399,1,2))
        b[2].append((0,0,3,6))
        self.assertTrue(same_prefill(a,b))
        self.assertFalse(same_prefill(a, (*b[:3],896)))
        b[2].append((1,16,2,4))
        self.assertFalse(same_prefill(a,b))


if __name__ == "__main__":
    unittest.main()
