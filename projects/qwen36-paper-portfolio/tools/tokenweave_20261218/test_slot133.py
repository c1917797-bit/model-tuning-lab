import itertools
import unittest

from slot133 import limits, validate, locate


def simulated(widths, order):
    starts = {k: 2*j+1 for j,k in enumerate(order)}
    ends = {k: s+len(widths[k])-1 for k,s in starts.items()}
    frames = []
    for i in range(1, max(ends.values())+1):
        p = int(i <= max(starts.values()))
        active = [k for k in starts if starts[k] < i <= ends[k]]
        g = sum(widths[k][-1] if i == ends[k] else 2 for k in active)
        frames.append((p, p*128, len(active), g))
    return frames, starts


class SlotTest(unittest.TestCase):
    def test_population(self):
        for choices in itertools.product(([1]*11, [1]*9+[2], [1]+[2]*5), repeat=3):
            widths = dict(zip("abc",choices))
            for order in itertools.permutations(widths):
                frames,actual = simulated(widths,order)
                starts,ends,possible = limits(frames,widths)
                self.assertTrue(validate(starts,ends,widths,actual))
                self.assertTrue(all(actual[k] in possible[k] for k in widths))

    def test_ambiguity(self):
        widths = {"a":[1,2,1,1], "b":[1,1,2,1]}
        frames,actual = simulated(widths,"ab")
        starts,ends,possible = limits(frames,widths)
        self.assertEqual(possible["a"],[1,3])
        self.assertEqual(possible["b"],[1,3])
        self.assertTrue(validate(starts,ends,widths,{"a":3,"b":1}))
        self.assertFalse(validate(starts,ends,widths,{"a":3,"b":3}))
        self.assertEqual(locate(frames,widths["a"],3,starts),
                         dict(packet=2,width=2,offset=1,steps=[2,4],shapes=["mixed","ragged"]))

    def test_distinct_ends(self):
        widths = {"a":[1,1,1,1,1],"b":[1,2,2]}
        frames,actual = simulated(widths,"ab")
        starts,ends,possible = limits(frames,widths)
        self.assertEqual(possible,{"a":[1],"b":[3]})
        self.assertTrue(validate(starts,ends,widths,actual))
        self.assertFalse(validate(starts,ends,widths,{"a":3,"b":1}))

    def test_reject_gap(self):
        widths={"a":[1,2,2,1]}
        frames,actual=simulated(widths,"a")
        frames[1]=(0,0,1,1)
        with self.assertRaises(ValueError):
            limits(frames,widths)


if __name__ == "__main__":
    unittest.main()
