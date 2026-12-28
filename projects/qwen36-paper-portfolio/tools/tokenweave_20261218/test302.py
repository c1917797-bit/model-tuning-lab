import unittest
from pathlib import Path
from types import SimpleNamespace
import random

import build297
import build302
from subblock301 import derive
from impact301 import eligible
from collections import OrderedDict


class TestVariant(unittest.TestCase):
    def test_pins(self):
        old = build297.WHEEL
        here = Path(__file__).resolve().parent
        payload = derive((here/"intake297.py").read_bytes())
        self.assertEqual(build297.digest(payload),
                         "3f87d0db0cf944e201b519e879973c61620c1730492e134544c155f92b1e13bb")
        with build302.configure(here):
            self.assertEqual(build297.WHEEL,"q38_weave-0.2.2rc2-py3-none-any.whl")
            self.assertEqual(len(build297.PAYLOAD),10)
            self.assertIn("q38_weave-0.2.2rc2.dist-info/METADATA",build297.PAYLOAD)
        self.assertEqual(build297.WHEEL,old)
        self.assertNotEqual(old,build302.WHEEL)

    def test_offline_matches_first(self):
        scope = {}
        payload = derive((Path(__file__).parent/"intake297.py").read_bytes())
        exec(compile(payload,"intake.py","exec"),scope)
        cache = OrderedDict()
        live = scope["_SharedPrefixes"]()
        rng = random.Random(301)
        for _ in range(1200):
            ids = [[rng.randrange(320)]*224+[rng.randrange(2)]*rng.choice([0,5,12,672])
                   for _ in range(rng.randrange(1,8))]
            expected = eligible(cache,ids)
            actual = [live.observe(SimpleNamespace(num_prompt_tokens=len(x),prompt_token_ids=x),896)
                      for x in ids]
            self.assertEqual(expected,actual[0])
            self.assertEqual(len(cache),len(live.recent))
            self.assertLessEqual(len(cache),256)


if __name__ == "__main__":
    unittest.main()
