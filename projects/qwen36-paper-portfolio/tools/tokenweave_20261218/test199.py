"""Cross-window checks and isolated, non-qualifying deployment tests."""
from datetime import datetime
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

import census199 as c
import make199 as w
import probe199 as p


class Cutover(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual((datetime.fromisoformat(w.STOP)-datetime.fromisoformat(w.START)).total_seconds(),172800)

    def test_prefix(self):
        self.assertEqual(list(c.boundary(98)), list(range(20,99,3)))
        self.assertEqual(c.interval(c.boundary(122)[-1])[1],14042)
        for t in (95,99,125):
            with self.assertRaises(ValueError):
                c.boundary(t)

    def test_prior(self):
        proof=dict(release_vs_control=32,matched_tokens=16384,response_control_exact=True,
                   same_geometry=True,same_packet_widths=32,first_change_records_equal=True,
                   full_changed_streams_reproduced=8,changed=8,free_all_ids_equal=False)
        import json
        data=dict(direct_calls=1,projection_rows=[7904],pids=[1,2,3,4],input_checks=756,output_checks=756)
        with patch.object(p.sp,"check_output",side_effect=lambda *a,**kw:json.dumps(proof)), \
             patch.object(p,"read",return_value=dict(proof=data)):
            self.assertEqual(p.gate(Path("/foo/bar"),32),proof)
            for k,v in (("matched_tokens",16383),("same_geometry",False),("same_packet_widths",31)):
                with patch.dict(proof,{k:v}),self.assertRaises(ValueError):
                    p.gate(Path("/foo/bar"),32)
            with patch.dict(data,output_checks=755),self.assertRaises(ValueError):
                p.gate(Path("/foo/bar"),32)

    def test_overlay(self):
        plugins={"name":"sha"}
        delta=dict(Q38_WEAVE_MODE="verify",VLLM_PLUGINS="base,q38_weave")
        with patch.object(p.base,"spec",side_effect=lambda *a:(dict(plugins=plugins,plugin_env=delta),{})), \
             patch.object(p.deploy,"files",return_value=plugins), \
             patch.object(p.deploy,"overlay",return_value=dict(delta,Q38_WEAVE_MODE="measure")) as overlay, \
             patch.object(p.score.q,"sha_env",return_value="test"):
            args=SimpleNamespace(env={"BASE":"same"}),{},Path("/test"),1,"key",{}
            plan,env=p.entry(*args)
            self.assertTrue(plan["free"])
            self.assertFalse(plan["formal"] or plan["lossless"])
            self.assertEqual(env["BASE"],"same")
            self.assertEqual(env["Q38_WEAVE_MODE"],"measure")
            overlay.return_value["EXTRA"]="bad"
            with self.assertRaises(ValueError):
                p.entry(*args)


if __name__=="__main__":
    unittest.main()
