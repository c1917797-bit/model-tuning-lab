import unittest

import audit225 as a


class Witness(unittest.TestCase):
    def make(self):
        return dict(profile=32,index=17,reference="plan",formal=False,lossless=False,
             tokens=119473,owner="witness",proof=dict(pids=[1,2,3,4],input_checks=252,
             output_checks=252,mixed_events=1,direct_calls=0,scored_case_attribution=False),
             versus_AB=[dict(exact=384,different=[],frozen_lost=[],last_lost=[],
             geometry_exact=True,prefill_matches=[True]*12),dict(exact=383,different=[2122])])

    def test_exact(self):
        self.assertEqual(a.one(32,17,self.make(),"plan")["ordinal"],2122)
        self.assertEqual(len(a.CASES),7)
        self.assertEqual(set(a.CASES)-set(a.OLD),{(32,17),(64,17)})

    def test_fail_closed(self):
        for path,val in [(("proof","output_checks"),0),(("formal",),True),
                (("proof","pids"),[1,2,3,3]),(("versus_AB",0,"geometry_exact"),False),
                (("versus_AB",0,"frozen_lost"),[2122]),(("versus_AB",1,"different"),[2142]),
                (("reference",),"other"),(("versus_AB",0,"prefill_matches"),[True])]:
            record=self.make()
            dst=record
            for key in path[:-1]:
                dst=dst[key]
            dst[path[-1]]=val
            with self.assertRaises(ValueError):
                a.one(32,17,record,"plan")
