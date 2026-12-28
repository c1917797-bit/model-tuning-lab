from collections import Counter
import unittest
import zipfile
from pathlib import Path

from layout354 import delta, minimum_cover, relative, specialize
from guard23_deploy import ALLOWED


class LayoutAudit(unittest.TestCase):
    def test_deployed_computation_and_historical_guard(self):
        plugin = Path(__file__).resolve().parents[2]/"plugin/q38_weave/wheels"
        with zipfile.ZipFile(plugin/"q38_weave-0.2.0-py3-none-any.whl") as archive:
            src = archive.read("q38_weave/vtc22.py").decode()
        specialize(src, set(ALLOWED))
        with self.assertRaises(ValueError):
            specialize(src, set(ALLOWED)-{(20,2688,0,20)})
        with self.assertRaises(ValueError):
            specialize(src.replace("spec.squeeze(0)", "other.squeeze(0)"), set(ALLOWED))
        with self.assertRaises(ValueError):
            specialize(src.replace("merged_out.index_copy_(1,", "merged_out.index_copy_(0,"), set(ALLOWED))

    def test_exact_minimum_coverage(self):
        self.assertEqual(minimum_cover({1:set(),2:set()})["choices"], [[]])
        self.assertEqual(minimum_cover({1:{"a"},2:{"b"},3:{"a","b"}}),
                         dict(missing=2,rounds=1,choices=[[3]]))
        self.assertEqual(minimum_cover({1:{"a"},2:{"b"},3:{"a"}})["choices"],
                         [[1,2],[2,3]])

    def test_inclusive_first_difference(self):
        self.assertEqual(relative([], [1,2]), {"absent":2})
        self.assertEqual(relative([3,5], [2,3,4,5,6]), {"earlier":1,"at":2,"later":2})
        for steps in ([2,1], [1,1], [0]):
            with self.assertRaises(ValueError):
                relative(steps,[2])

    def test_distinguish_placement_and_mixed_geometry(self):
        # The same row placement can serve different counts of prefill requests.
        frame = (1, 200, 1, 2)
        hit = dict(hits=[0,1], shape=[2,200,0,2])
        ref = dict(mixed={(1,200,1,2,1)}, vtc_shape={(2,200,0,2,0)})
        gap, steps, other = delta(ref, {1:hit,2:hit,3:dict(hits=[])},
                                  [frame,(2,200,1,2),frame])
        self.assertEqual(gap, Counter({(2,200,0,2,1):2}))
        self.assertEqual(steps, [1,2])
        self.assertEqual(other, [2])
        gap, steps, other = delta(ref, {1:dict(hits=[])}, [frame])
        self.assertEqual((dict(gap),steps,other), ({},[],[]))


if __name__=="__main__":
    unittest.main()
