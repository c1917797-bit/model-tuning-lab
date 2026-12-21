"""Synthetic controls for free26_sse. No retained request data."""
from pathlib import Path
import tempfile
import unittest

import free26_sse as f


class Compare(unittest.TestCase):
    def test_equal(self):
        a=[1]*512
        d=f.compare(a,a,a,a)
        self.assertIsNone(d["av"])
        self.assertFalse(d["also_parent"])
        self.assertFalse(d["same_first_alternative"])

    def test_same_index_different_ids(self):
        a=[1]*512
        v=[2]+a[1:]
        m=[3]+a[1:]
        self.assertFalse(f.compare(a,v,m,m)["same_first_alternative"])
        self.assertFalse(f.compare(a,v,v,m)["also_parent"])

    def test_common_prefix(self):
        a=[1]*512
        v=a[:183]+[4]+a[184:]
        m=v[:-1]+[3]
        d=f.compare(a,v,m,v)
        self.assertEqual((d["av"],d["am"],d["ap"],d["vm"]),(184,184,184,512))
        self.assertTrue(d["also_parent"])

    def test_seal(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)
            req=dict(min_tokens=512,max_tokens=512,n=1,stream=True,ignore_eos=True,
                     return_token_ids=True,prompt=[2]*4)
            (path/"request.json").write_text(f.json.dumps(req))
            ids=[0]*512
            frame=dict(choices=[dict(index=0,token_ids=ids,finish_reason="length")])
            raw=("data: "+f.json.dumps(frame)+"\n\ndata: [DONE]\n").encode()
            (path/"response.sse").write_bytes(raw)
            rec=dict(key=path.name,sse_sha256=f.sha256(raw).hexdigest(),output_token_ids=ids)
            (path/"receipt.json").write_text(f.json.dumps(rec))
            self.assertEqual(f.read(path,4),(req,ids))
            (path/"response.sse").write_bytes(raw+b"\n")
            with self.assertRaises(ValueError):
                f.read(path,4)


if __name__=="__main__":
    unittest.main()
