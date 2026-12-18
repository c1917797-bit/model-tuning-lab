import unittest
from compare_arrivals import emitted


class Emission(unittest.TestCase):
    def test_prefill_drafts_and_cap(self):
        def step(start, w, n, accepted):
            return dict(rows=[[k,start,w,int(accepted is not None)] for k in range(34)],
                        results=[[n, accepted] for _ in range(34)])
        frames=[step(0,100,1,None),step(100,32668,1,None),step(32768,2,1,False),
                step(32769,1,1,None)]+[step(32770+2*i,2,2,True) for i in range(255)]
        rows=emitted(frames)
        self.assertEqual(len(rows[0]),512)
        self.assertEqual([x["role"] for x in rows[7][:5]],
                         ["prefill","rejected","direct","accepted","bonus"])
        self.assertEqual(rows[7][-1]["role"],"accepted")
        self.assertEqual(rows[7][-1]["slot"],7)
        with self.assertRaises(ValueError):
            emitted(frames[:-1])
