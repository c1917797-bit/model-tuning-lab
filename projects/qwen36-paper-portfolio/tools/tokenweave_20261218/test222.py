"""Recipe and client receipt regression tests, no model required."""
from pathlib import Path
import tempfile
import unittest
import json

from recipe222 import recipe, request, PARAMS, digest


class RecipeTest(unittest.TestCase):
    def test_command(self):
        doc = (Path(__file__).resolve().parents[2]/"reports/Q38_WEAVE_VALIDATION.md").read_text(encoding="utf-8")
        for limit in (33280,66048):
            flags = recipe(doc,limit,4411)
            self.assertEqual(flags[flags.index("--port")+1],"4411")
            self.assertEqual(flags[flags.index("--max-model-len")+1],str(limit))
            self.assertEqual(json.loads(flags[flags.index("--speculative-config")+1])["num_speculative_tokens"],1)
            self.assertIn("--enable-prefix-caching",flags)
        with self.assertRaises(ValueError):
            recipe(doc+doc,33280,4411)

    def test_clock_and_binding(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            wire = folder/"response.sse"
            wire.write_bytes(b"fixture")
            body = folder/"request.json"
            body.write_text(json.dumps(dict(PARAMS,prompt=[1]*32768)),encoding="utf-8")
            row = dict(response_id="t",key="request-00",output_tokens=512,ok=True,error=None,submit_ns=5,done_ns=800)
            events = [dict(received_ns=100,token_ids=[0]),dict(received_ns=611,token_ids=[1]*511),
                      dict(received_ns=780,token_ids=[])]
            record = dict(row,request_sha256=digest(body),sse_sha256=digest(wire),http_status=200,
                          output_token_ids=[0]+[1]*511,events=events,finish_reasons=["length"],
                          usage=[dict(completion_tokens=512,prompt_tokens=32768,prompt_tokens_details=dict(cached_tokens=0))])
            (folder/"receipt.json").write_text(json.dumps(record),encoding="utf-8")
            m,_,_,_ = request(folder,row["key"],32,row)
            self.assertEqual((m["ttft_ns"],m["tpot_ns"],m["done_ns"]),(95,1,800))
            wire.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                request(folder,row["key"],32,row)
