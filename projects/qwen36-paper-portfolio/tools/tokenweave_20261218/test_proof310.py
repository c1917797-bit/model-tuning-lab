"""Adversarial rows for the S310 answer join, no NPU dependencies."""
import json
from pathlib import Path
import tempfile
import unittest
from proof310 import answers,compare


class Proof(unittest.TestCase):
    def setUp(self):
        self.x=([3,5],"a","stop",None)
        self.y=([3,6],"b","stop",None)

    def test_difference_position(self):
        self.assertEqual(compare(101,[self.x,self.y],[self.y,self.y],[self.y,self.y]),{101:2})

    def test_prefix(self):
        short=([3],"a","stop",None)
        self.assertEqual(compare(71,[self.x],[short],[short]),{71:2})

    def test_invalid_claims(self):
        for other in [([3,5],"b","stop",None),([3,5],"a","length",None),([3,5],"a","stop",44),self.y]:
            with self.assertRaises(ValueError):
                compare(11,[self.x],[self.x],[other])
        with self.assertRaises(ValueError):
            compare(12,[self.x],[([3,5],"a","stop",7)],[([3,5],"a","stop",7)])
        with self.assertRaises(ValueError):
            compare(13,[self.x],[self.x],[])

    def test_input_and_order(self):
        req=dict(model="test",prompt=[[1,2]],max_tokens=2)
        c=dict(index=0,token_ids=[3,5],prompt_token_ids=[1,2],text="a",finish_reason="stop")
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            (folder/"REQUEST.json").write_text(json.dumps(req),encoding="utf-8")
            def row(**changes):
                (folder/"RESPONSE.json").write_text(json.dumps(dict(model="test",choices=[dict(c,**changes)])),
                                                     encoding="utf-8")
                return answers(folder,req)
            self.assertEqual(row(),[self.x])
            for bad in (dict(index=1),dict(token_ids=[]),dict(prompt_token_ids=[2,1]),dict(finish_reason="error")):
                with self.assertRaises(ValueError):
                    row(**bad)


if __name__=="__main__":
    unittest.main()
