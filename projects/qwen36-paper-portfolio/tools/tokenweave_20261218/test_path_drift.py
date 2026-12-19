import unittest
from types import SimpleNamespace
import path_drift as p


class PlacementHistory(unittest.TestCase):
    def test_histories(self):
        rows = [[["other", 0, 5, 0], ["k", 3, 4, 0]], [["k", 7, 3, 0]]]
        self.assertEqual(p.histories(rows, "k", 10), [(3,4,5,9,1,2), (7,3,0,3,0,1)])
        for k in ("unknown", "other"):
            with self.assertRaises(ValueError):
                p.histories(rows,k,10)
        rows[1][0][1:] = [8,2,0]
        with self.assertRaises(ValueError):
            p.histories(rows,"k",10)

    def test_stable_final_slot_does_not_prove_same_history(self):
        keys = [str(i) for i in range(32)]
        def arm(reverse):
            first = [[k,0,3,0] for k in (keys[::-1] if reverse else keys)]
            last = [[k,3,7,0] for k in keys]
            e = SimpleNamespace(width=32, slot=2, start=12, length=2, rows=64, offset=4,
                                draft="equal", step=46+reverse)
            return dict(after=sorted(keys),layout=[first,last],first_placed=[1+reverse]*32,
                        rows=[dict(ids=[0,0,int(reverse and i==2)]) for i in range(34)],
                        events=[[e,e,e]]*34)
        result = p.analyze(arm(False),arm(True),10,keys)
        self.assertEqual(result["all"]["same_splits"],32)
        self.assertEqual(result["all"]["same_prefill_local_geometry"],0)
        self.assertEqual(result["by_outcome"]["full"]["same_local_position_at_cut"],1)
        self.assertEqual(result["by_outcome"]["full"]["same_sampler_step_at_cut"],0)
        self.assertEqual(result["by_outcome"]["exact"]["requests"],31)


if __name__=="__main__":
    unittest.main()
