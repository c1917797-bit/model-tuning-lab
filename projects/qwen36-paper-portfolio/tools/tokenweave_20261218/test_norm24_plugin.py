"""Synthetic FX chains and receipts, with actual generated plugin bytes."""
import json
import sys
from types import FunctionType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import norm24_plugin as gen
import stack22
import test_live
import test_vtc22_audit as fixture
from test_vtc22_audit import emit, load
from test_weave import inputs, Event, check_bits


def fx(d,fault):
    v=torch.ops.vllm
    norm=torch.ops._C_ascend.npu_add_rms_norm_bias
    a=v.all_reduce(v.unquantized_gemm.default(d["x"],d["wo"],None),"tp:0")
    h,_,r=norm.default(a,d["res"],d["w1"],None,1e-6)
    u=v.unquantized_gemm(h,d["wup"],None)
    y=torch.ops.npu.npu_swiglu.default(u)
    z=v.all_reduce.default(v.unquantized_gemm(y,d["wd"],None),"tp:0")
    h,_,r=norm(z,r,d["w2"],None,1e-6)
    q=v.unquantized_gemm(h,d["wq"],None)
    if fault=="unknown":
        return h+1
    out={"res2":r,"q":q}
    if "ba" in d and fault!="missing":
        w=d["ba"].clone() if fault=="weight" else d["ba"]
        out["ba"]=v.unquantized_gemm.default(h,w,None)
        if fault=="duplicate":
            v.unquantized_gemm(h,w,None)
    return out


class Consumer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        base=fixture.Receipt
        base.setUpClass()
        cls.addClassCleanup(base.doClassCleanups)
        cls.parent=base.root/"tw22stack"
        cls.old=stack22.deploy(base.tri,cls.parent,True)
        cls.deployments={r:gen.deploy(cls.parent,base.root/r,r,True) for r in gen.COUNTS}

    def setUp(self):
        self.fx=fixture.Receipt("test_matching_reports")
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.fx.stage=fixture.Receipt.root/self._testMethodName
        scope=patch.dict(sys.modules)
        scope.start()
        self.addCleanup(scope.stop)

    def plugin(self,route):
        d=fixture.Receipt.root/route
        for name in ("tw_stream","tw_capture","tw_lean"):
            sys.modules[name]=load(d/(name+".py"))
        return load(d/"tw_live.py")

    def test_pins_and_isolation(self):
        self.assertEqual(self.old["manifest_sha256"],gen.PARENT)
        for route,doc in self.deployments.items():
            path=fixture.Receipt.root/route
            self.assertEqual(doc,gen.deploy(self.parent,path,route))
            self.assertEqual({name for name,pin in self.old["files"].items()
                              if doc["files"][name]!=pin},{"tw_live.py","tw_lean.py","audit_live.py"})
            with self.assertRaises(FileExistsError):
                gen.deploy(self.parent,path,route,True)
        with self.assertRaisesRegex(ValueError,"drift"):
            gen.deploy(self.parent,fixture.Receipt.root/"ba","both")
        with self.assertRaisesRegex(ValueError,"independent"):
            gen.deploy(self.parent,self.parent/"nested","ba",True)

    def test_all_weight_links_and_interleave_rejection(self):
        def weight(i,shape):
            return NS(weight=NS(data_ptr=lambda:i,shape=shape,dtype="bf16",device=0))
        layers=[]
        for i in range(64):
            b=NS(mlp=NS(gate_up_proj=weight(100+i,(8704,5120)),down_proj=weight(200+i,(5120,4352))))
            out=weight(i,(5120,1536))
            if i%4==3:
                b.self_attn=NS(o_proj=out,qkv_proj=weight(300+i,(3584,5120)))
            else:
                b.linear_attn=NS(out_proj=out,in_proj_qkvz=weight(300+i,(4096,5120)),
                     in_proj_ba=weight(400+i,(24,5120)),gqa_interleaved_layout=False)
            layers.append(b)
        live=self.plugin("both")
        table=live.table(layers)
        self.assertEqual(len(table),63)
        self.assertEqual((table[3][5],table[19][5]),(404,420))
        layers[4].linear_attn.gqa_interleaved_layout=True
        with self.assertRaisesRegex(RuntimeError,"BA layout"):
            live.table(layers)

    def check_fx(self,route,verify,fault=None):
        live=self.plugin(route)
        n,k=80,24
        order=live.flow.indices(torch,"cpu",n,k)
        d=inputs(n)
        cpu,orig,_=test_live.fixture(d,verify)
        t=cpu.torch
        t.stack=torch.stack
        fn=FunctionType(fx.__code__,dict(torch=t))
        graph=test_live.Graph(fn)
        native=cpu.linear
        def linear(x,w):
            if w is cpu.d.get("ba"):
                return torch.nn.functional.linear(x.float(),w.float()).bfloat16()
            return native(x,w)
        def candidate(x,w):
            z=linear(x,w)
            if fault=="bit" and block.layer==19 and w is cpu.d.get("ba"):
                z.view(torch.int16)[0,0]^=1
            return z
        cpu.linear=linear
        t.nn.functional.linear=candidate
        mapping={}
        layers=[]
        for i in range(63):
            row=dict(d,wo=d["wo"].clone())
            mode="full" if (i+1)%4==3 else "ba"
            if mode=="ba":
                row["ba"]=torch.arange(96,dtype=torch.float).reshape(24,4).bfloat16()
            if route not in (mode,"both"):
                mode=None
            mapping[row["wo"].data_ptr()]=(i,d["wup"].data_ptr(),d["wd"].data_ptr(),
                d["wq"],mode,row["ba"].data_ptr() if mode=="ba" else None)
            layers.append(row)
        block=live.Block(t,orig.group,mapping,n,order,k,cpu.comm,verify)
        def sequence(active):
            residual=d["res"]
            out=[]
            for i,row in enumerate(layers):
                cpu.d=row
                result=graph.fx_run_eagerly(dict(row,res=residual),fault if active and i==19 else None)
                residual=result["res2"]
                out.append({name:val for name,val in result.items() if name!="res2" or i==62})
            return out
        expected=sequence(False)
        with patch.object(Event,"synchronize",lambda ev:None,create=True):
            got=block.run(test_live.Graph,lambda:sequence(True))
        self.assertEqual((block.ba_count,block.full_count),gen.COUNTS[route])
        self.assertEqual((block.alt_links,block.pending_alt),(62,None))
        self.assertEqual(len(block.flags),189 if verify else 0)
        self.assertEqual(len(block.inputs),63 if verify else 0)
        self.assertTrue(all(block.flags))
        if fault=="bit":
            self.assertEqual([i for i,v in enumerate(block.ba_flags) if not v],[14])
        else:
            self.assertTrue(all(block.ba_flags))
            for g,r in zip(got,expected):
                check_bits(self,g,r)

    def test_both_modes_all_63_layers(self):
        for route in gen.COUNTS:
            for verify in (True,False):
                with self.subTest(route=route,verify=verify):
                    self.check_fx(route,verify)

    def test_fail_closed_and_bit_guard(self):
        self.check_fx("both",True,"bit")
        for fault in ("missing","duplicate","unknown","weight"):
            old=test_live.Graph.fx_run_eagerly
            with self.subTest(fault=fault),self.assertRaises((RuntimeError,TypeError)):
                self.check_fx("both",False,fault)
            self.assertIs(test_live.Graph.fx_run_eagerly,old)

    def test_owner_coverage_and_rejection(self):
        route="both"
        self.fx.new=fixture.Receipt.root/route
        self.fx.doc=self.deployments[route]
        with patch.dict(sys.modules,vtc22=load(self.fx.new/"vtc22.py")):
            audit=load(self.fx.new/"vtc22_audit.py")
        def add(path,rows):
            if path.name.startswith("rank-"):
                for row in rows[1:]:
                    row.update(ba_calls=47,full_calls=16,route24=route)
                    if "checks" in row:
                        row.update(input_checks=189,input_failed=[],ba_checks=47,ba_failed=[])
            emit(path,rows)
        for mode in ("verify","measure"):
            with patch.object(fixture,"audit",audit),patch.object(fixture,"emit",add):
                root,report=self.fx.fixture(mode)
            a,b=root/"live.json",root/"direct.json"
            emit(a,[report])
            emit(b,[audit.inspect(root,report,mode)])
            out=gen.coverage(self.fx.doc,root,a,b)
            self.assertEqual(out["ba_checks"],4*70*47 if mode=="verify" else 0)
            path=root/"candidate"/"q38_weave"/"rank-0.jsonl"
            rows=[json.loads(line) for line in path.read_bytes().splitlines()]
            rows[-1]["ba_calls"]=46
            emit(path,rows)
            with self.assertRaisesRegex(ValueError,"consumer proof"):
                gen.coverage(self.fx.doc,root,a,b)


if __name__=="__main__":
    unittest.main()
