import unittest

from ranks173 import verify_steps


class Check(unittest.TestCase):
    def setUp(self):
        self.layers=[j for j in range(64) if j%4!=3]
        self.event=dict(event="mixed",step=1,rank=0,hits=self.layers,checked=48,failed=[],
                        calls=self.layers,fallback={})
        self.proj=dict(step=1,n=8048,k=2688,calls=63,checks=189,input_checks=189,
                       failed=[],input_failed=[])

    def test_exact(self):
        ev,p=verify_steps([self.event],[self.proj],self.layers,0)
        self.assertEqual(p,[self.proj])
        self.assertEqual(ev[0]["checked"],48)

    def test_no_activation_is_visible(self):
        ev,p=verify_steps([dict(self.event,hits=[],checked=0,fallback={"shape":48})],[],self.layers,0)
        self.assertFalse(p)
        self.assertEqual(ev[0]["hits"],[])

    def test_incomplete_or_duplicate(self):
        for change in (dict(hits=[0]*48),dict(calls=self.layers[1:]),dict(rank=2),
                       dict(checked=0),dict(failed=[1]),dict(fallback={"shape":1})):
            with self.assertRaises(ValueError):
                verify_steps([dict(self.event,**change)],[],self.layers,0)

    def test_failure_retained(self):
        for change in (dict(input_failed=[0]),dict(failed=[1]),dict(step=2),
                       dict(checks=188),dict(input_checks=188),dict(calls=62),dict(k=2048)):
            with self.assertRaises(ValueError):
                verify_steps([],[dict(self.proj,**change)],self.layers,0)

    def test_short_answer_can_retire_before_last_prefill(self):
        from exit173 import feasible
        steps=[(1,100,0,0),(1,200,1,1),(1,90,1,2)]
        ok=feasible(steps,[100,200,90],[2,50,5])
        self.assertTrue(ok["compatible"])
        self.assertEqual(ok["before_last"],1)
        self.assertFalse(feasible(steps,[100,200,90],[4,50,5])["compatible"])
        self.assertFalse(feasible(steps,[200,100,90],[2,50,5])["compatible"])

    def test_short_answer_must_retire(self):
        from exit173 import feasible
        steps=[(1,100,0,0),(1,200,1,1),(1,90,2,2)]
        self.assertFalse(feasible(steps,[100,200,90],[2,50,5])["compatible"])
        self.assertTrue(feasible(steps,[100,200,90],[3,50,5])["compatible"])
