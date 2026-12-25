import unittest

from review195 import FUTURE,inventory


class Transition(unittest.TestCase):
    def states(self):
        return {(k,i):"empty" for i in FUTURE for k in (32,64)}

    def test_partial(self):
        states=self.states()
        for idx,(left,right) in enumerate((("empty","empty"),("A","empty"),("A","A"),
                                            ("done","A"),("done","done"))):
            states[32,74],states[64,74]=left,right
            result=inventory(states)
            self.assertEqual(len(result["partial"]),[0,1,2,1,0][idx])
            self.assertEqual(sum(map(len,result["sealed"].values())),[0,0,0,1,2][idx])

    def test_sealed(self):
        report=inventory(dict.fromkeys(self.states(),"done"))
        self.assertEqual(report["sealed"]["32"],FUTURE)
        self.assertEqual(report["sealed"]["64"],FUTURE)
        self.assertFalse(report["partial"])

    def test_invalid_order(self):
        for k,i,v in ((64,74,"A"),(32,74,"done"),(32,74,"unknown"),(32,77,"A")):
            states=self.states()
            states[k,i]=v
            with self.assertRaises(ValueError):
                inventory(states)

    def test_unmeasured_gap(self):
        states=self.states()
        states[32,74]=states[64,74]=states[32,77]="A"
        with self.assertRaises(ValueError):
            inventory(states)
