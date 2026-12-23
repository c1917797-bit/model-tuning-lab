"""CPU-only tests for the rendered S129 source. No compiler or device claims."""
from hashlib import sha256
from math import ceil
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import adapt129 as a


class Pointer:
    def __init__(self, tensor, label, offset=0):
        self.tensor=tensor
        self.label=label
        self.offset=offset

    def __add__(self,offset):
        return Pointer(self.tensor,self.label,self.offset+offset)


class Emulation:
    """Evaluate the actual emitted scalar loop, including lookahead and masks."""
    def __init__(self, name):
        self.pid=0
        self.trace=[]
        lang=ModuleType("triton.language")
        stub=ModuleType("triton")
        stub.jit=lambda f:f
        stub.cdiv=lambda x,y:(x+y-1)//y
        stub.language=lang
        lang.constexpr=int
        lang.program_id=lambda axis:self.pid
        lang.cdiv=stub.cdiv
        lang.minimum=lambda a,b:t.clamp_max(a,b) if t.is_tensor(a) else min(a,b)
        lang.arange=t.arange
        lang.load=self.load
        lang.store=self.store
        lang.zeros=lambda shape,dtype:t.zeros(shape,dtype=dtype)
        lang.float32=t.float32
        lang.bfloat16=t.bfloat16
        lang.trans=lambda x:x.T
        lang.dot=self.dot
        self.env={}
        with patch.dict(sys.modules,{"triton":stub,"triton.language":lang}):
            exec(a.render(name),self.env)

    def load(self,ptr,mask=None,other=None):
        self.trace.append((ptr.label,int(ptr.offset[0,0])))
        assert int(ptr.offset.min())>=0 and int(ptr.offset.max())<ptr.tensor.numel()
        out=ptr.tensor.flatten()[ptr.offset]
        return t.where(mask,out,other) if mask is not None else out

    def dot(self,x,w,acc):
        self.trace.append(("dot",None))
        assert x.dtype==w.dtype==t.bfloat16 and acc.dtype==t.float32
        return acc+x.float()@w.float()

    def store(self,ptr,v,mask=None):
        self.trace.append(("store",int(ptr.offset[0,0])))
        assert v.dtype==t.bfloat16 and ptr.label=="Y"
        assert int(ptr.offset.min())>=0 and int(ptr.offset.max())<ptr.tensor.numel()
        valid=t.ones_like(ptr.offset,dtype=t.bool) if mask is None else mask.expand_as(ptr.offset)
        ids=ptr.offset[valid]
        self.writes.flatten()[ids]+=1
        ptr.tensor.flatten()[ids]=v[valid]

    def check(self,m,n,k,p):
        bm,bn,bk=self.env["TILE"]
        ntiles=ceil(m/bm)*(n//bn)
        ahead=self.env["PREFETCH"]
        generator=t.Generator().manual_seed(7)
        x=t.randint(-2,3,(m,k),generator=generator).bfloat16()
        w=t.randint(-2,3,(n,k),generator=generator).bfloat16()
        y=t.full((m,n),t.nan,dtype=t.bfloat16)
        self.writes=t.zeros((m,n),dtype=t.int32)
        emitted=[]
        for pid in range(p):
            self.trace=[]
            self.pid=pid
            self.env["_persist129"](Pointer(x,"X"),Pointer(w,"W"),Pointer(y,"Y"),m,n,k,
                                    bm,bn,bk,p,ahead,m%bm!=0)
            amount=ntiles//p+int(pid<ntiles%p)
            tiles=list(range(len(emitted),len(emitted)+amount))
            emitted.extend(tiles)
            segments=[(tile,part) for tile in tiles for part in range(k//bk)]
            expected=[]
            for j,(tile,part) in enumerate(segments):
                def issue(q):
                    v,b=segments[q]
                    i,col=divmod(v,n//bn)
                    expected.extend([("X",i*bm*k+b*bk),("W",col*bn*k+b*bk)])
                if not ahead or not j:
                    issue(j)
                if ahead and j+1<len(segments):
                    issue(j+1)
                expected.append(("dot",None))
                if (part+1)*bk==k:
                    i,col=divmod(tile,n//bn)
                    expected.append(("store",i*bm*n+col*bn))
            if expected!=self.trace:
                raise AssertionError("incorrect tile, segment, prefetch or store order")
        assert len(emitted)==ntiles and bool((self.writes==1).all())
        ref=(x.float()@w.float().T).bfloat16()
        assert t.equal(y.view(t.int16),ref.view(t.int16))


class Adapt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old=t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads,old)

    def test_fixed_source(self):
        names=("common","prefetch","common64","prefetch64")
        self.assertEqual(tuple(a.VARIANTS),names)
        pins=set()
        for name in names:
            text=a.render(name)
            self.assertEqual(text,a.render(name))
            pins.add(sha256(text.encode()).hexdigest())
            impl=Emulation(name).env
            self.assertIs(impl["run"],impl["linear"])
            self.assertEqual((*impl["TILE"],impl["PREFETCH"],None),a.VARIANTS[name])
            for bad in ("import adapt129","npu_swiglu","functional.linear","num_stages","triton.autotune"):
                self.assertNotIn(bad,text)
        self.assertEqual(len(pins),4)
        with self.assertRaises(ValueError):
            a.render("other")

    def test_full_and_tail_same_linear(self):
        for name in a.VARIANTS:
            with self.subTest(name=name):
                sim=Emulation(name)
                sim.check(256,384,384,2)
                sim.check(257,384,384,4)
                sim.check(1,128,128,1)

    def test_full_k_boundary_prefetch(self):
        for k in (5120,4352):
            for name in ("common","prefetch","prefetch64"):
                Emulation(name).check(37,256,k,1)

    def test_exact_launch_and_format_guards(self):
        device=NS(type="npu",index=0)
        allocated=[]
        def tensor(shape,fmt=2):
            return NS(device=device,dtype=t.bfloat16,shape=shape,fmt=fmt,dim=lambda:len(shape),
                      is_contiguous=lambda:True,new_empty=allocate)
        def allocate(shape):
            allocated.append(shape)
            return tensor(shape)
        launched=[]
        class Kernel:
            def __getitem__(self,grid):
                return lambda *args:launched.append((grid,args))
        with patch.dict(sys.modules,{"torch_npu":NS(get_npu_format=lambda x:x.fmt)}), \
             patch.object(t,"npu",NS(current_device=lambda:0),create=True):
            for name,(bm,bn,bk,ahead,_) in a.VARIANTS.items():
                env=Emulation(name).env
                env.update(_persist129=Kernel(),_cores129=lambda device:20)
                for m,k,n in ((2304,5120,8704),(2304,4352,5120),(2576,5120,8704),(2610,4352,5120)):
                    x,w=tensor((m,k)),tensor((n,k))
                    result=env["run"](x,w)
                    self.assertEqual(result.shape,(m,n))
                    self.assertEqual(launched[-1],((20,),(x,w,result,m,n,k,bm,bn,bk,20,ahead,m%bm!=0)))
                for x,w in ((tensor((0,5120)),tensor((8704,5120))),
                            (tensor((2304,5120)),tensor((8704,5120),29)),
                            (tensor((2304,4352)),tensor((8704,5120))),
                            (tensor((2304,4352)),tensor((4096,4352))),
                            (tensor((2**29,5120)),tensor((8704,5120)))):
                    with self.assertRaises(ValueError):
                        env["run"](x,w)
        self.assertEqual(len(allocated),16)
        self.assertEqual(len(launched),16)


if __name__=="__main__":
    unittest.main()
