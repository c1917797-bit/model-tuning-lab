"""Independent packing oracle and CPU tensor contracts for grid25."""
from collections import Counter
import json
import unittest
from types import SimpleNamespace
import grid25 as grid
import tri21_flow
import tw_stream


SCOPE={"reference":tw_stream}
exec(compile(tri21_flow.LAYOUT,"<original tri21 permutation>","exec"),SCOPE)
permutation=SCOPE["permutations"]


def indices(meta):
    for group in range(meta["groups"]):
        for j,start,count in meta["views"]:
            base=j*meta["k"]+group*(meta["piece_rows"][j]//meta["groups"])+start
            yield from range(base,base+count)


class Mapping(unittest.TestCase):
    def test_all_eligible_widths(self):
        count=Counter()
        total=0
        for n in range(7168,8065,2):
            k=tri21_flow.width(n)
            _,inv=permutation(n,k)
            spec=json.loads(json.dumps(grid.metadata(n,k)))
            self.assertEqual(list(indices(spec)),inv,n)
            self.assertEqual(spec["groups"]*spec["rows_per_group"],n)
            self.assertEqual(spec["view_count"],len(spec["views"]))
            self.assertEqual(spec["view_count"]*spec["groups"],36)
            self.assertEqual(sum(spec["piece_rows"]),n)
            total+=n
            count[spec["view_count"]]+=1
        self.assertEqual(total,3419584)
        self.assertEqual(set(count),{3,6,9,18})

    def test_actual_frames_and_shifted_cuts(self):
        for n,count in ((7184,9),(7200,3),(7722,6),(7218,6),(7188,3),(7186,18)):
            for k in (tri21_flow.width(n),tri21_flow.width(n)+384):
                p=grid.metadata(n,k)
                self.assertEqual(p["view_count"],count)
                self.assertEqual(list(indices(p)),permutation(n,k)[1])
                p["views"].clear()
                self.assertEqual(len(grid.metadata(n,k)["views"]),count)

    def test_geometry_rejected(self):
        for n,k in ((0,0),(7187,2304),(7188,2303),(7188,-12),(7188,3589),
                    (24,12),(30,12),(True,12),(48,12.0)):
            with self.assertRaises(ValueError):
                grid.metadata(n,k)


class TensorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch as t
        except ImportError:
            raise unittest.SkipTest("CPU torch unavailable")
        cls.t=t
        cls.threads=t.get_num_threads()
        t.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.t.set_num_threads(cls.threads)

    def verify(self,n,d):
        t=self.t
        k=tri21_flow.width(n)
        order,_=permutation(n,k)
        # Work in raw signed 16-bit lanes so signed zero and NaN payloads
        # are also checked in exact permutation tests.
        raw=t.arange(n*d,dtype=t.int32).reshape(n,d).to(t.int16)
        ref=raw.view(t.bfloat16)
        tensors=[ref.index_select(0,t.tensor(p)) for p in (order[:k],order[k:2*k],order[2*k:])]
        origins={x.untyped_storage().data_ptr() for x in tensors}
        counts=[]
        def checked_cat(chunks,dim):
            self.assertEqual(dim,1)
            self.assertEqual({x.untyped_storage().data_ptr() for x in chunks},origins)
            counts.append(len(chunks))
            return t.cat(chunks,dim=dim)
        restored=grid.merge(SimpleNamespace(cat=checked_cat),iter(tensors),n,k)
        self.assertEqual(counts,[grid.metadata(n,k)["view_count"]])
        self.assertTrue(restored.is_contiguous())
        self.assertEqual(tuple(restored.shape),(n,d))
        self.assertEqual(restored.dtype,t.bfloat16)
        self.assertTrue(t.equal(raw,restored.view(t.int16)))

    def test_all_live_widths(self):
        for n in range(7168,8065,2):
            self.verify(n,7)

    def test_projection_shapes(self):
        for n,d in ((7184,5120),(7200,3584),(7722,4096),(7218,3584),(7188,24),(7186,24)):
            self.verify(n,d)

    def test_incompatible_inputs(self):
        t=self.t
        x=t.ones((12,8),dtype=t.bfloat16)
        for parts in ((x,x),(x,x,x,x),(x,x,x.float()),(x,x,x[:5]),
                      (x,x,x[:,:4]),(x,x,x.t().contiguous().t()),(x[0],x,x),
                      (x,x,t.empty(x.shape,dtype=x.dtype,device="meta"))):
            with self.assertRaises(ValueError):
                grid.merge(t,parts,36,12)
