"""Private-plan controls with synthetic PROMPT and rank records."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch
import unittest

import record36 as r

KEY = "request-22"
PLACES = list(range(14915,14947))


class Archive(unittest.TestCase):
    def setUp(self):
        self.ids = [5]*65536
        self.sha = "a"*64
        self.files = dict(A=Path("A/request.json"),B=Path("B/request.json"))
        record = dict(prompt=r.pref.z.OBS.token_hash(self.ids),request=self.sha,
                      hidden="secret-hidden",logits="secret-logits")
        anchors = {(KEY,i):dict(inputs=["i"]*4,local_sums=["s"]*4,reduced="r",
                                loc=dict(length=7176,local=13)) for i in r.pref.ANCHORS}
        arm = (dict(ids="secret-ids"),dict(records={KEY:record}),anchors)
        self.arms = {"A":arm,"B":deepcopy(arm)}
        self.summary = dict(request=KEY,prompt_length=65536,layer=0,
            observed=dict(blocks=dict(A=[],B=[]),equal_probe_rows=12,first_output_change=80,
                          first_draft_change=81,same_first_hidden=False,same_first_logits=False),
            inferred_k64=dict(counts=dict(different_signature=32),first=dict(different_signature=14915)))

    def pack(self):
        with patch.object(r.record34,"payload",return_value=(self.sha,self.ids)), \
             patch.object(r,"positions",return_value=PLACES):
            return r.pack(self.summary,self.arms,self.files)

    def test_scoped_plan_and_decimal_anchor_keys(self):
        doc = self.pack()
        self.assertEqual(doc["positions"],PLACES)
        self.assertEqual(doc["path"],str(self.files["A"]))
        self.assertEqual(doc["sha"],self.sha)
        self.assertEqual(doc["hashes"],dict(A=self.sha,B=self.sha))
        self.assertEqual(set(doc["observations"]),{"A","B"})
        for refs in doc["observations"].values():
            self.assertEqual(set(refs),set(map(str,r.pref.ANCHORS)))
            self.assertEqual(set(refs["0"]),{"inputs","local_sums","reduced","loc"})
        self.assertNotIn("secret",json.dumps(doc))
        self.assertFalse(doc["formal"] or doc["numerical_approval"])

    def test_prompt_and_rank_drift(self):
        self.arms["B"][2][KEY,7167]["inputs"][3] = "changed"
        with self.assertRaisesRegex(ValueError,"reference"):
            self.pack()
        self.ids[0] = 4
        with self.assertRaisesRegex(ValueError,"prompt"):
            self.pack()

    def test_duplicate_path_and_mismatched_selection(self):
        self.files["B"] = self.files["A"]
        with self.assertRaisesRegex(ValueError,"independent"):
            self.pack()
        self.summary["inferred_k64"]["first"]["different_signature"] = 14916
        with self.assertRaisesRegex(ValueError,"signature"):
            self.pack()

    def test_positions_cover_real_boundaries_only(self):
        seq = [dict(start=i*7168,q=min(7168,65536-i*7168),offset=0,total=7168,
                    native_height=7168,split=False,geometry_source="target")
               for i in range(10)]
        seq[-1]["q"]=896
        seq.append(dict(seq[-1],start=65408,q=128))
        blocks = dict(A=seq,B=deepcopy(seq))
        blocks["B"][-2]["offset"] = 590
        with patch.object(r.pref.p,"signature",new=lambda point:point["local"]//600):
            result = r.positions(blocks)
        self.assertEqual(result[0],64512+10)
        self.assertTrue(all(64512<=k<65536 for k in result))
        blocks["B"][0]["geometry_source"] = "unobserved"
        with self.assertRaisesRegex(ValueError,"height"):
            r.positions(blocks)
        blocks["B"][0]["start"] = 1
        with self.assertRaisesRegex(ValueError,"chunk"):
            r.positions(blocks)


if __name__=="__main__":
    unittest.main()
