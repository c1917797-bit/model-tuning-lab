"""CPU checks for BF16 ordering and exchange semantics. No HCCL timing."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import exchange34 as e


class FakeGroup:
    def __init__(self,xs,rank):
        self.xs,self.rank = xs,rank
        self.calls=0

    def all_to_all_single(self,out,x):
        self.calls += 1
        assert x is self.xs[self.rank]
        assert out.data_ptr()!=x.data_ptr()
        for src,part in enumerate(out.chunk(4)):
            part.copy_(self.xs[src].chunk(4)[self.rank])


class TestExchange(unittest.TestCase):
    def test_rounding_and_quarters(self):
        import torch as t
        rng=t.Generator().manual_seed(4103)
        xs=[t.randn((24,5120),generator=rng,dtype=t.bfloat16) for _ in range(4)]
        before=[x.clone() for x in xs]
        with t.no_grad():
            outputs=[]
            for rank in range(4):
                group=FakeGroup(xs,rank)
                y=e.exchange(t,group,xs[rank],rank)
                self.assertEqual(group.calls,1)
                self.assertTrue(y.is_contiguous())
                self.assertEqual(tuple(y.shape),(6,5120))
                self.assertEqual(y.dtype,t.bfloat16)
                outputs.append(y)
            full=t.cat(outputs)
            for i,(a,b,c,d) in enumerate(e.ORDER):
                begin=i*2
                row=[x[begin:begin+2].float() for x in xs]
                expected=(row[a]+row[b]).bfloat16()
                expected=(expected.float()+row[c]).bfloat16()
                expected=(expected.float()+row[d]).bfloat16()
                self.assertTrue(t.equal(full[begin:begin+2].view(t.int16),expected.view(t.int16)))
                self.assertFalse(t.equal(sum(row).bfloat16(),expected))
            self.assertTrue(all(t.equal(a,b) for a,b in zip(xs,before)))

    def test_invalid_run(self):
        import torch as t
        x=t.ones((12,5120),dtype=t.bfloat16)
        for z,rank in ((x.float(),0),(x,4),(x[1:],0),(x[:,:-1],0),(x[::2],0)):
            with self.assertRaisesRegex(RuntimeError,"A2A input"):
                e.exchange(t,None,z,rank)

    def test_frozen_zone_order(self):
        zones=[dict(zone=i,matches=1,trees=[[[[a,b],c],d]]) for i,(a,b,c,d) in enumerate(e.ORDER)]
        doc=dict(passed=True,calibration=dict(step=35,layer=2,rows=7200,source="o",
                                             mode="identity",unique_zones=12,zones=zones))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"source.json"
            p.write_text(json.dumps(doc))
            with self.assertRaisesRegex(RuntimeError,"digest"):
                e.frozen(p)
            with patch.object(e,"TREE",sha256(p.read_bytes()).hexdigest()):
                self.assertEqual(e.frozen(p),[list(z) for z in e.ORDER])
            zones[0]["trees"]=zones[1]["trees"]
            p.write_text(json.dumps(doc))
            with patch.object(e,"TREE",sha256(p.read_bytes()).hexdigest()):
                with self.assertRaisesRegex(RuntimeError,"tree order"):
                    e.frozen(p)

    def test_private_namespace(self):
        self.assertIs(e.r.edge.__globals__["collect"],e.r.collect)
        hook=e.private(e.r.edge,collect=None)
        self.assertIsNone(hook.__globals__["collect"])
        self.assertIs(e.r.edge.__globals__["collect"],e.r.collect)
        self.assertIs(e.r.audit.__globals__["plan"],e.r.plan)


if __name__=="__main__":
    unittest.main()
