"""Receipt regressions for the HTTP loss audit, without NPU or model data."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import loss208 as m


class LossTest(unittest.TestCase):
    def test_positions(self):
        for other,pos in (([1,2],None),([1,3],2),([1],2),([1,2,9],3),([2,1],1)):
            self.assertEqual(m.first_diff([1,2],other),pos)

    def test_raw_not_hex(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"s"
            part=src/"32/part-122"
            root=src.parent/"o/native/batch-15467"
            for d in (part,root):
                d.mkdir(parents=True)
            def put(path,data):
                path.write_text(json.dumps(data),encoding="utf-8")
                return m.digest(path)
            row=dict(ordinal=15468,length=2,finish="stop",last=True,correct=True,missing=False,
                     ids=sha256(b"[7,8]").hexdigest())
            put(part/"A.score.json",dict(owner="o",spec=dict(first_ordinal=15468),scored=[row]))
            answer=root/"RESPONSE.json"
            def write_wire(ids):
                token=put(answer,dict(choices=[{},dict(index=1,token_ids=ids,finish_reason="stop")]))
                put(root/"HTTP.json",dict(request=put(root/"REQUEST.json",{}),response=token))
            write_wire([7,8])
            with patch.object(m,"packets",return_value={15468:dict(first=15467,prefill=[(2,5,0,0)],gap=0)}):
                def run():
                    return m.sample(src,32,122,"A",15468)
                ids,out=run()
                self.assertEqual(ids,[7,8])
                self.assertEqual(out["length"],2)
                put(answer,{})
                with self.assertRaisesRegex(ValueError,"changed response"):
                    run()
                write_wire([7,9])
                with self.assertRaisesRegex(ValueError,"unbound IDs"):
                    run()


if __name__=="__main__":
    unittest.main()
