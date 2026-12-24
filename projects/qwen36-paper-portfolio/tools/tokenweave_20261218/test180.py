"""Audit-mode separation. No remote dependencies."""
import unittest
from ranks173 import verify_steps


class Measure(unittest.TestCase):
    def setUp(self):
        self.event=dict(rank=0,event="mixed",step=1,calls=[0,1],failed=[],
                        hits=[0],checked=0,fallback={"shape":1})
        self.proj=dict(step=1,n=7172,k=2304,calls=63)

    def verify(self,mode="measure"):
        return verify_steps([self.event],[self.proj],[0,1],0,mode)

    def test_measure(self):
        self.verify()
        with self.assertRaises(ValueError):
            self.verify("verify")

    def test_no_fake_checks(self):
        self.proj.update(checks=189,input_checks=189,failed=[],input_failed=[])
        with self.assertRaises(ValueError):
            self.verify()
        self.event["checked"]=1
        self.verify("verify")

    def test_bad_shape(self):
        self.proj["n"]=7173
        with self.assertRaises(ValueError):
            self.verify()

    def test_bad_coverage(self):
        self.event["fallback"]={}
        with self.assertRaises(ValueError):
            self.verify()

    def test_no_projection(self):
        verify_steps([self.event],[],[0,1],0,"measure")
        with self.assertRaises(ValueError):
            verify_steps([],[self.proj,self.proj],[0,1],0,"measure")
