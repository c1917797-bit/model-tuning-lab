from collections import OrderedDict
import unittest

import impact293 as imp


class Projection(unittest.TestCase):
    def test_hot(self):
        cache = OrderedDict()
        body = [[9]*897, [2]*1792]
        self.assertFalse(imp.seen(cache, body))
        self.assertTrue(imp.seen(cache, [[2]*896+[77]]))
        self.assertFalse(imp.seen(cache, [[2]*896]))
        self.assertFalse(imp.seen(cache, [[2]*1793]))
        self.assertFalse(imp.seen(OrderedDict(), body))

    def test_unique_reuse(self):
        prompts = [[7]*(896+x) for x in [258, *([270]*29), 350, 294]]
        self.assertEqual(len(prompts), 32)
        frames = [(1,258,0,0), (29,7830,1,2)]
        self.assertEqual(imp.packed(prompts, frames, 32*896), "full")
        self.assertEqual(imp.packed(prompts, [frames[0],(16,4320,1,2)], 32*896), "short")
        self.assertIsNone(imp.packed(prompts, frames, 31*896))
        self.assertIsNone(imp.packed(prompts, [frames[0],(29,7800,1,2)], 32*896))


if __name__ == "__main__":
    unittest.main()
