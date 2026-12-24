from pathlib import Path
import unittest
from unittest.mock import patch
import long174 as diag
import admit174


class Verify(unittest.TestCase):
    def setUp(self):
        self.proof=dict(projection_rows=[8048],input_checks=756,output_checks=756,pids=[1,2,3,4],
                        resident=0,mixed_events=3,direct_calls=192)
        self.receipt=dict(wheel=diag.WHEEL,formal=False,diagnostic_only=True,proof=self.proof,
                          versus_native=dict(profile=32,count=128,frozen=dict(lost=[])))
        self.stats=dict(mixed_steps=3,geometry_sha256="g")

    def test_pilot(self):
        admit174.ready_coverage(self.receipt,32)
        for change in (dict(wheel="old"),dict(formal=True),dict(diagnostic_only=False)):
            with self.assertRaises(ValueError):
                admit174.ready_coverage(dict(self.receipt,**change),32)

    def test_guarded(self):
        self.receipt["versus_native"]["profile"]=64
        self.proof.update(resident=692,input_checks=0,output_checks=0,projection_rows=[],direct_calls=0)
        admit174.ready_coverage(self.receipt,64)
        with self.assertRaises(ValueError):
            diag.check_coverage(self.proof,[],self.stats)
        self.proof["resident"]=0
        with self.assertRaises(ValueError):
            admit174.ready_coverage(self.receipt,64)

    def test_new_regression(self):
        self.receipt["versus_native"]["frozen"]["lost"]=[1]
        with self.assertRaises(ValueError):
            admit174.ready_coverage(self.receipt,32)

    def test_coverage(self):
        self.assertTrue(diag.check_coverage(self.proof,[8048],self.stats)["direct_exercised"])
        for change in (dict(projection_rows=[7200]),dict(input_checks=755),dict(output_checks=0),
                       dict(mixed_events=0)):
            with self.assertRaises(ValueError):
                diag.check_coverage(dict(self.proof,**change),[8048],self.stats)

    def test_no_service_without_verified_source(self):
        with patch.object(diag.runner,"serve",side_effect=AssertionError("device")):
            with self.assertRaises((ValueError,FileNotFoundError)):
                diag.main("run",Path("/tmp/absent"),32,"wrong")
