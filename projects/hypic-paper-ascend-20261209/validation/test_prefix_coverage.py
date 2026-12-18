"""Receipt integrity checks. No external weights, questions or devices."""
import json
from pathlib import Path
import tempfile
import unittest

from audit_prefix_quality import check_native, initial_events, sha
from prefix_answer_only import service_source
from derive_prefix_hot import DEV1, DEV2


class PrefixCoverage(unittest.TestCase):
    def setUp(self):
        self.ids = [f"chatcmpl-{i:016x}" for i in range(383)]
        self.rows = [dict(request_id=rid+"-123456ab",mode="native",prefix_sha=None,
                          num_computed_tokens=0,num_scheduled_tokens=1200) for rid in self.ids]

    def test_accounting(self):
        self.assertEqual(check_native(self.rows,self.ids[::-1]),383)
        for key,value in dict(mode="hot",prefix_sha="abc",num_computed_tokens=1,
                              num_scheduled_tokens=0,request_id=self.rows[0]["request_id"]).items():
            with self.subTest(key=key),self.assertRaises(ValueError):
                check_native(self.rows[:-1]+[dict(self.rows[-1],**{key:value})], self.ids)
        with self.assertRaises(ValueError):
            check_native(self.rows[:-1],self.ids)

    def test_sealed_phase(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            folder = path/"prefix"
            folder.mkdir()
            quality = path/"quality"/"example"
            quality.mkdir(parents=True)
            (quality/"details.jsonl").write_text("".join(json.dumps(dict(response_id=i))+"\n"
                                                          for i in self.ids))
            events = {}

            def log(filename, rows):
                chunk = b"".join(json.dumps(x).encode()+b"\n" for x in rows)
                events[filename] = dict(lines=len(rows),sha256=sha(chunk))
                (folder/filename).write_bytes(chunk+b'{"event":"later"}\n')

            for i in range(4):
                log(f"worker-{i}.jsonl",[dict(event="init",rank=i,physical=i+2,code="abc")])
            (path/"pre-challenge-events.json").write_text(json.dumps(events))
            self.assertEqual(initial_events(path,"abc","pre-challenge")["native"],0)
            log("scheduler.jsonl",self.rows)
            (path/"natural-events.json").write_text(json.dumps(events))
            self.assertEqual(initial_events(path,"abc","natural")["native"],383)
            (folder/"worker-2.jsonl").write_bytes(b"{}\n")
            with self.assertRaises(ValueError):
                initial_events(path,"abc","natural")

    def test_choice_service_only_changes_wheel(self):
        x,y = service_source(1),service_source(2)
        self.assertEqual(x.replace(DEV1,DEV2).replace("dev1 wheel","dev2 wheel"),y)
        self.assertIn(DEV2,y)
        self.assertNotIn('str(waves),"run"',y)
        self.assertIn('str(active),"run"',y)
        compile(y,"answer_only_2.py","exec")


if __name__=="__main__":
    unittest.main()
