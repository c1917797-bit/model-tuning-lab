"""Private policy render and layout contracts, no device required."""
from pathlib import Path
from types import ModuleType
import unittest
import torch

import select37 as s
import test_pack33 as fixtures


def private(mode,name):
    x=ModuleType(mode)
    x.__file__=str(s.HERE/name)
    x.weights=s.weights
    exec(compile(s.render(mode,Path(x.__file__).read_bytes()),x.__file__,"exec"),vars(x))
    return x


class TestSelective(unittest.TestCase):
    def test_scopes(self):
        p=private("pack","pack33.py")
        for root in ("","language_model."):
            active,guard=p._scope(root)
            self.assertEqual(len(active),173)
            self.assertEqual(len(guard),131)
            self.assertEqual({k for _,k,_ in active},{"g","o","qz"})
            self.assertEqual(len({n for _,_,n in active+guard}),304)
            self.assertEqual(p._summary(root,p.SHAPES)["role_counts"],
                             dict(g=63,o=63,qz=47,q=0,d=0))

    def test_switch(self):
        p=private("pack","pack33.py")
        m,_=fixtures.build(True)
        ops=fixtures.CastDouble()
        before={n:x.data_ptr() for n,x in m.named_parameters()}
        proof=p._pack(m,torch,ops,fixtures.CPU,fixtures.SMALL,ops)
        self.assertEqual(proof["exact_roundtrips"],173)
        for n,x in m.named_parameters():
            self.assertEqual(before[n]!=x.data_ptr(), n in proof["names"])
        self.assertEqual(proof["source_storages_released"],173)
        self.assertEqual(len(proof["protected_formats"]),131)

    def test_fail_closed(self):
        for mode in s.PARENTS:
            with self.assertRaises(ValueError):
                s.render(mode,b"bad")
        with self.assertRaises(ValueError):
            s.weights(2048)

    def test_chain_policy(self):
        c=private("chain","chain32.py")
        table={k:2 for k in c.KEYS.values()}
        for w in (4096,3584):
            info=c.spec(table,{"C":"c","Z":"goz"},w)
            self.assertEqual(set(info["packed"]),set(s.weights(w)))
            self.assertEqual(info["actual"]["Z"]["wd"],2)
            self.assertEqual(info["actual"]["Z"]["wq"],29 if w==4096 else 2)
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            c.spec(dict(table,wd=29),{"C":"c","Z":"goz"},3584)

    def test_range_policy(self):
        r=private("range","range33.py")
        self.assertEqual(len(r.HEIGHTS),80)
        for w in (3584,4096):
            ops=fixtures.CastDouble()
            data={k:torch.zeros((w if k=="wq" else 4,2),dtype=torch.bfloat16) for k in r.WEIGHTS}
            dims={k:list(x.shape) for k,x in data.items()}
            params,packed=r.pack(torch,ops,data,dims,{k:2 for k in data})
            r.switch(ops,params,packed)
            for k,x in params.items():
                self.assertEqual(ops.get_npu_format(x),29 if k in s.weights(w) else 2)
