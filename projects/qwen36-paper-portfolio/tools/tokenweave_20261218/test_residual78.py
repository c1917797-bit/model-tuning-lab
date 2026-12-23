"""Synthetic CPU-only coverage for S78. No service data or NPU required."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import residual78 as r


TAIL = [(10,1,7000,2,3,200.0), (11,0,0,3,6,70.0), (12,0,0,3,5,320.0),
        (13,0,0,3,6,80.0), (14,0,0,3,5,330.0), (15,0,0,3,5,340.0),
        (16,0,0,2,2,170.0), (17,0,0,2,3,185.0)]
ARM = dict(first_step=10,last_step=17,steps=8,wall_s=1.8,decode_s=1.495,
           log_sha256="test", counts=dict(decode_2x=2,decode_other=5),
           seconds=dict(decode_2x=.15,decode_other=1.345))


class TestResidual(unittest.TestCase):
    def test_histogram_and_unique_reference(self):
        out=r.census(TAIL,ARM)
        self.assertEqual(out["non_full_q2"]["steps"],[12,14,15,16,17])
        self.assertEqual(out["non_full_q2"]["mean_ms"],269)
        self.assertEqual(out["after_first_per_geometry"]["steps"],[14,15])
        self.assertAlmostEqual(out["after_first_per_geometry"]["seconds"],.67)
        self.assertEqual(out["singleton_geometries"],2)
        self.assertEqual(out["repeated_geometries"],1)
        single,pair,three=out["groups"]
        self.assertTrue(single["all_single"])
        self.assertEqual((pair["single_rows"],pair["double_rows"]),(1,1))
        self.assertEqual(three["reference"]["steps"],[11,13])
        self.assertEqual(three["matched_steps"],[12,14])
        self.assertEqual(three["repeats"],2)
        self.assertEqual(out["matched"]["unmatched_count"],3)
        self.assertAlmostEqual(out["matched"]["conditional_saved_s"],.50)
        self.assertAlmostEqual(out["matched_after_first"]["conditional_saved_s"],.25)

    def test_budget_and_empty_matches(self):
        b=r.census(TAIL,ARM)
        a=dict(b,wall_s=1.3)
        value=r.budget(a,b,.8)
        self.assertAlmostEqual(value["zero_cost_all_non_full_q2"]["remaining_s"],-.545)
        self.assertAlmostEqual(value["zero_cost_after_first_per_geometry"]["remaining_s"],.13)
        self.assertAlmostEqual(value["matched_same_d_only"]["remaining_s"],.30)
        with self.assertRaises(ValueError):
            r.budget(a,b,.79)
        zero=dict(ARM,steps=1,last_step=10,decode_s=0,counts=dict(decode_other=0,decode_2x=0),
                  seconds=dict(decode_other=0,decode_2x=0))
        c=r.census(TAIL[:1],zero)
        self.assertEqual(c["groups"],[])
        self.assertIsNone(c["non_full_q2"]["mean_ms"])
        value=r.budget(a,c,.8)
        self.assertIsNone(value["matched_same_d_only"])
        self.assertIsNone(value["required_pct_of_non_full_q2"])

    def test_drift(self):
        for last in ((18,0,0,2,3,185.), (17,0,0,2,5,185.), (17,0,0,2,1,185.),
                     (17,0,0,2,3,185.1), (17,0,0,2,3,float("nan")), (17,1,5,2,3,185.)):
            with self.assertRaises(ValueError):
                r.census(TAIL[:-1]+[last],ARM)
        for changes in (dict(first_step=11),dict(steps=7),dict(decode_s=2.0)):
            with self.assertRaises(ValueError):
                r.census(TAIL,dict(ARM,**changes))

    def test_files_and_report_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp).resolve()/"D"
            folder=d/"tw65-budget.G2ooYd9s"
            folder.mkdir(parents=True)
            pins,doc={},{}
            for n in (32,64):
                refs=[]
                pair=dict(remaining_s=.8)
                for role,wall in (("A",1.3),("B",1.8)):
                    name=role+str(n)
                    path=d.parent/name/"server.stdout"
                    path.parent.mkdir()
                    log=name+"\n"+"".join(
                        f"Iteration({i}): {p} context requests, {c} context tokens, "
                        f"{count} generation requests, {g} generation tokens, "
                        f"iteration elapsed time: {ms} ms\n" for i,p,c,count,g,ms in TAIL)
                    path.write_bytes(log.encode())
                    pin=sha256(path.read_bytes()).hexdigest()
                    refs.append((name,pin))
                    pair[role]=dict(ARM,log_sha256=pin,wall_s=wall)
                pins[n]=refs
                doc["Q"+str(n)]=pair
            report=folder/"report.json"
            report.write_bytes(json.dumps(doc).encode())
            with patch.object(r.w,"SOURCES",pins), patch.object(r.w,"read",return_value=doc) as rebuild, \
                 patch.object(r,"S65",sha256(report.read_bytes()).hexdigest()):
                result=r.read(d)
                json.dumps(result,allow_nan=False)
                self.assertFalse(any(result[k] for k in ("graph_hits_observed","model_claim",
                    "formal","new_inference","numerical_admission","causal_attribution")))
                self.assertEqual(result["Q64"]["A"]["log_sha256"],pins[64][0][1])
                rebuild.return_value={}
                with self.assertRaisesRegex(ValueError,"report drift"):
                    r.read(d)
                rebuild.return_value=doc
                path.write_bytes(b"edited")
                with self.assertRaisesRegex(ValueError,"source drift"):
                    r.read(d)
                report.write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError,"source drift"):
                    r.read(d)


if __name__=="__main__":
    unittest.main()
