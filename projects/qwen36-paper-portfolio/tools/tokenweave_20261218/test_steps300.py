import unittest
from steps300 import classify, locate


class CheckPositions(unittest.TestCase):
    def test_distance(self):
        self.assertEqual(classify([2,4],[1,2,3,4,7]),dict(before=1,at_gap=2,later=2))
        self.assertEqual(classify([],[3]),dict(no_gap_in_round=1))

    def test_invalid_steps(self):
        for v in ([1,1],[9,1],[0]):
            with self.assertRaises(ValueError):
                classify(v,[3])

    def test_real_mixed_index(self):
        event = dict(step=1, shape=[20,2688,0,20], scheduled=2708,
                     requests=11, spec=10, hits=list(range(48)))
        frames = [(1,7168,0,0),(1,2688,10,20)]
        self.assertEqual(locate(frames,[event]),[2])
        self.assertEqual(locate(frames,[dict(event,hits=[])]),[])
        for bad in [dict(hits=[1]),dict(spec=8),dict(step=0)]:
            with self.assertRaises(ValueError):
                locate(frames,[dict(event,**bad)])


if __name__ == "__main__":
    unittest.main()
