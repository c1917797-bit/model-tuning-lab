import unittest
from audit_weave import overlap, verdict


class Gate(unittest.TestCase):
    def events(self):
        names = {"o.0":0, "o.1":1, "ar1.0":1,"ar1.1":2,"mlp.0":2,"mlp.1":3,
                 "ar2.0":3,"ar2.1":4,"q.0":4,"q.1":5}
        return {key+"."+suffix:start+t for key,start in names.items()
                for suffix,t in (("start",0),("end",1))}

    def test_intervals(self):
        ev=self.events()
        self.assertEqual(overlap(ev),[1,1,1,1])
        ev["mlp.1.start"]=1
        with self.assertRaises(RuntimeError):
            overlap(ev)

    def test_control(self):
        f=dict(step=17,rows=7184,layer=3)
        w=[dict(**f,baseline=["q"],trials=[]) for _ in range(4)]
        self.assertFalse(verdict(f,w)["trials"])
        w[2]["trials"]=[{}]
        with self.assertRaises(RuntimeError):
            verdict(f,w)

    def test_missing_rank(self):
        with self.assertRaises(RuntimeError):
            verdict(dict(step=17,rows=7184,layer=3),[])
