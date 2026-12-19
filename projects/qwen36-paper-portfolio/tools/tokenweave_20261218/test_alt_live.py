"""Exercise the generated state machine without torch, devices or a service."""
from hashlib import sha256
from types import ModuleType, SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

import alt_live
import lean_depth


class Rows:
    # Distinct objects model independently allocated native and candidate outputs.
    dtype = "bf16"
    def __init__(self,values):
        self.v = tuple(values)
        self.shape = (len(self.v),1)
    def __len__(self):
        return len(self.v)
    def data_ptr(self):
        return id(self)
    def view(self,dtype):
        return self
    def __eq__(self,other):
        return Mask(self.v==other.v)


class Mask:
    def __init__(self,bit):
        self.bit = bit
    def __and__(self,finite):
        return Mask(self.bit and finite)
    def all(self):
        return self.bit


def add(a,b):
    return Rows((x+y)%65521 for x,y in zip(a.v,b.v))


def permute(x,indices):
    return Rows(x.v[i] for i in indices)


def passthrough(x,*args):
    return x


class Graph:
    def fx_run_eagerly(self):
        raise AssertionError("unexpected fallback")


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = lean_depth
        cls.source = d.render(d.HERE,d.HERE/"tw_lean.py",6,6)["tw_live.py"]
        cls.rendered = alt_live.render(cls.source)

    def test_strict_source_and_trace(self):
        self.assertEqual(sha256(self.source).hexdigest(),alt_live.INPUT_SHA256)
        self.assertEqual(alt_live.render(self.source),self.rendered)
        for bad in (self.source+b" ",self.rendered):
            with self.assertRaises(ValueError):
                alt_live.render(bad)
        anchor = b"def with_oracle_workspace("
        self.assertEqual(self.source.split(anchor)[1],self.rendered.split(anchor)[1])

    def chain(self,verify,problem=None):
        idx,inv = (2,0,3,1),(1,3,0,2)
        original = Rows([4,8,2,6])
        x = Rows([5,3,1,7])
        native_last = original
        packed_last = None
        markers,restores,native_calls,submits = [],[],[],[]

        def select(y,dim,order):
            self.assertEqual((dim,order),(0,inv))
            restores.append(block.layer)
            return permute(y,order)

        def norm(y,res,w,bias,eps):
            nonlocal native_last
            self.assertTrue(verify)
            if w=="one":
                self.assertIs(res,native_last)
                native_calls.append(block.layer)
            r = add(y,res)
            if w=="two":
                native_last = r
            return Rows(r.v),None,r

        def compute(t,d,ar,norm,order,k,stream):
            nonlocal packed_last
            i = block.layer
            submits.append(i)
            self.assertEqual((d["packed_in"],d["packed_out"]),(i!=0,i!=62))
            self.assertIs(d["res"],packed_last if i else original)
            r = permute(d["res"],inv) if i else d["res"]
            one = add(d["x"],r)
            two = add(one,one)
            packed_last = permute(two,idx) if i<62 else two
            if problem=="bit" and i==7:
                packed_last = Rows([packed_last.v[0]^1,*packed_last.v[1:]])
            return dict(norm2=Rows(two.v),res2=packed_last,q=Rows(two.v))

        live = ModuleType("test_generated_alt_live")
        with patch.dict(sys.modules,{"tw_lean":NS(compute=compute)}):
            exec(compile(self.rendered,"<generated ALT>","exec"),live.__dict__)
        t = NS(bfloat16="bf16",int16="int16",isfinite=lambda x:True,index_select=select)
        weights = [Rows([i]) for i in range(63)]
        up,down,q = Rows([80]),Rows([81]),Rows([82])
        mapping = {w.data_ptr():(i,up.data_ptr(),down.data_ptr(),q) for i,w in enumerate(weights)}
        block = live.Block(t,NS(unique_name="tp"),mapping,4,(idx,inv),2,None,verify)

        def original_forward():
            r = expected = original
            for i,w in enumerate(weights):
                if i==1 and problem=="bypass":
                    block.reduce(passthrough,r,"tp")
                if i==1 and problem=="replace":
                    r = type(r)()
                if i==2 and problem=="stale":
                    r = markers[0]
                z = block.gemm(passthrough,x,w)
                z = block.reduce(passthrough,z,"tp")
                h,_,inner = block.norm(norm,z,r,"one",None,1e-6)
                h = block.gemm(passthrough,h,up)
                h = block.swiglu(passthrough,h)
                h = block.gemm(passthrough,h,down)
                h = block.reduce(passthrough,h,"tp")
                h,_,r = block.norm(norm,h,inner,"two",None,1e-6)
                block.gemm(passthrough,h,q)
                one = add(x,expected)
                expected = add(one,one)
                if i<62:
                    markers.append(r)
                    self.assertFalse(hasattr(r,"data_ptr"))
                    with self.assertRaises(TypeError):
                        _ = r[0]
                else:
                    self.assertIs(r,packed_last)
                    if problem!="bit":
                        self.assertEqual(r.v,expected.v)
            if problem=="coverage":
                block.alt_links -= 1
            return r

        old = Graph.fx_run_eagerly
        try:
            block.run(Graph,original_forward)
        finally:
            self.assertIs(Graph.fx_run_eagerly,old)
            if problem in ("bypass","replace","stale"):
                self.assertEqual(submits,[0,1] if problem=="stale" else [0])
        self.assertEqual(submits,list(range(63)))
        self.assertEqual(len(set(map(id,markers))),62)
        self.assertEqual(block.alt_links,62)
        self.assertIsNone(block.pending_alt)
        self.assertEqual(restores,list(range(62)) if verify else [])
        self.assertEqual(native_calls,list(range(63)) if verify else [])
        return block.flags

    def test_complete_forward_and_opaque_handoff(self):
        self.assertEqual(self.chain(False),[])
        self.assertEqual(self.chain(True),[True]*189)

    def test_independent_native_reference_after_one_bit_error(self):
        flags = self.chain(True,"bit")
        self.assertEqual(len(flags),189)
        self.assertEqual(flags.index(False),3*7)
        self.assertEqual(flags[3*7+1:3*7+3],[True,True])
        self.assertFalse(flags[3*8])

    def test_reject_stale_replaced_and_bypassed_marker_without_retry(self):
        for verify in (True,False):
            for issue in ("stale","replace","bypass","coverage"):
                with self.subTest(verify=verify,problem=issue):
                    with self.assertRaisesRegex(RuntimeError,"ALT"):
                        self.chain(verify,issue)


if __name__=="__main__":
    unittest.main()
