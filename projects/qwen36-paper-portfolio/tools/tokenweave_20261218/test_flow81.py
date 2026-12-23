"""CPU contract and synthetic event tests. No HCCL or performance claim."""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import os
import unittest
from unittest.mock import patch

import torch

import alt_flow
import alt22_flow
import flow81 as f
import lean_depth
import overlap26
import quad81 as q
import tri21_flow
from test_weave import CPU, check_bits, inputs


class Flow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        root = lean_depth.HERE
        plain = lean_depth.render(root,root/"tw_lean.py",6,6)["tw_lean.py"]
        tri = tri21_flow.render(alt_flow.render(plain))
        lean = alt22_flow.render(tri).decode()
        anchor = '            if packed_out and key == "res2":'
        cls.src = overlap26.edit(lean,anchor,overlap26.MERGE+anchor)

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("Q38_TW_RESTORE",None)

    def frame(self,n,out_width=5):
        d = inputs(n,out_width)
        route,inv = q.describe(n)
        flow,pin = f.compile_variant(self.src,route)
        self.assertEqual(pin,flow.source_sha256)
        self.assertEqual(pin,"de390141521617653b5414bb6c9dd79507cfd803e1cdbe26bef3cc4ee5a8b6d5")
        self.assertIsNot(route,flow.route)
        cpu = CPU(d)
        reference = flow.reference.compute(cpu.torch,d,cpu.ar,cpu.norm,trace=True)
        cpu.calls.clear()
        order = flow.indices(torch,"cpu",n,1920)
        self.assertEqual(order[1].tolist(),inv)
        self.assertEqual([x.tolist() for x in order],list(flow.permutations(n,1920)))
        pieces = tuple(d["res"].index_select(0,x) for x in order[0].split(route["pieces"]))
        edge = flow.ResidualPieces(pieces,cpu.comm,order,1920)
        state = dict(d,packed_in=True,packed_out=True,res=edge)
        return flow,state,cpu,order,reference

    def test_exact_pins_and_bad_route(self):
        self.assertEqual(sha256(self.src.encode()).hexdigest(),f.PARENT)
        route,_ = q.describe(7184)
        for src in (self.src+"\n",self.src.encode(),self.src.replace("ar(a)","a")):
            with self.assertRaisesRegex(ValueError,"control source"):
                f.compile_variant(src,route)
        for bad in (dict(route,pieces=[2304,2304,2576]),dict(route,logical=[]),
                    dict(route,pieces=[1920,1920,1920,1425]),dict(route,extra=1)):
            with self.assertRaises(ValueError):
                f.compile_variant(self.src,bad)
        for value in (True,0.0,1):
            changed = deepcopy(route)
            changed["logical"][0][0] = value
            with self.assertRaises(ValueError):
                f.compile_variant(self.src,changed)
        with patch.dict(os.environ,Q38_TW_RESTORE="copy"),self.assertRaises(ValueError):
            f.compile_variant(self.src,route)

    def test_actual_eleven_fields_and_handoffs(self):
        for i,n in enumerate((7184,7200,7722,7218,7696,7712,7212,7168,8064)):
            with self.subTest(n=n):
                flow,d,cpu,order,ref = self.frame(n,5+i%2)
                t = cpu.torch
                widths = [1920,1920,1920,n-5760]
                seen,joins,residual = defaultdict(list),[],[]
                def linear(x,w):
                    self.assertIs(cpu.active,cpu.main)
                    name = next(k for k in ("wo","wup","wd","wq") if d[k] is w)
                    y = cpu.linear(x,w)
                    if name!="wq":
                        seen[{"wo":"o","wup":"up","wd":"down"}[name]].append(y)
                    return y
                def act(x):
                    y = cpu.act(x)
                    seen["act"].append(y)
                    return y
                def ar(x):
                    self.assertIs(cpu.active,cpu.comm)
                    y = cpu.ar(x)
                    seen["ar1" if len(seen["ar1"])<4 else "ar2"].append(y)
                    return y
                def norm(x,res,w):
                    self.assertIs(cpu.active,cpu.comm)
                    y,r = cpu.norm(x,res,w)
                    if w is d["w1"]:
                        self.assertIs(res,d["res"].chunks[len(seen["norm1"])])
                        seen["norm1"].append(y)
                        seen["res1"].append(r)
                    else:
                        residual.append(r)
                    return y,r
                def cat(parts,dim=0):
                    self.assertIs(cpu.active,cpu.main)
                    joins.append(len(parts))
                    return torch.cat(parts,dim=dim)
                t.nn.functional.linear,t.ops.npu.npu_swiglu,t.cat = linear,act,cat
                out = flow.compute(t,d,ar,norm,order,1920,cpu.comm)
                self.assertEqual(joins,[48,48])
                self.assertEqual((len(cpu.main.waits),len(cpu.comm.waits)),(8,9))
                for op in ("wo","wup","act","wd","wq","ar","norm"):
                    self.assertEqual([h for k,_,h in cpu.calls if k==op],
                                     widths*(2 if op in ("ar","norm") else 1))
                edge = out["res2"]
                self.assertEqual([len(x) for x in edge.chunks],widths)
                self.assertTrue(all(x is y for x,y in zip(residual,edge.chunks)))
                out["res2"] = flow.logical_residual(t,edge,cpu.comm,order,1920)
                self.assertEqual(joins,[48,48,4])
                self.assertEqual(len(cpu.comm.waits),10)
                for key,parts in seen.items():
                    self.assertEqual([len(x) for x in parts],widths)
                    out[key] = torch.cat(parts).index_select(0,order[1])
                self.assertEqual(set(out),set(ref))
                self.assertEqual(len(out),11)
                check_bits(self,out,ref)

    def test_wrong_binding_never_issues_collectives(self):
        flow,d,cpu,order,_ = self.frame(7200)
        def run(state=d,ids=order,k=1920,stream=cpu.comm,**opts):
            flow.compute(cpu.torch,state,cpu.ar,cpu.norm,ids,k,stream,**opts)
        for opts in (dict(k=2304),dict(ids=None),dict(ids=order[::-1]),dict(stream=cpu.main),
                     dict(trace=True),dict(profile={}),dict(state=dict(d,packed_out=False)),
                     dict(state=dict(d,packed_in=False)),dict(stream=None)):
            with self.assertRaises(ValueError):
                run(**opts)
        with self.assertRaises(ValueError):
            flow.ResidualPieces(d["res"].chunks[:3],cpu.comm,order,1920)
        with self.assertRaises(ValueError):
            flow.indices(torch,"cpu",7184,1920)
        replacement = flow.indices(torch,"cpu",7200,1920)
        with self.assertRaisesRegex(ValueError,"bound"):
            run()
        with self.assertRaisesRegex(ValueError,"consumer"):
            run(ids=replacement)
        self.assertFalse(cpu.calls)

    def test_exception_fences_and_no_retry(self):
        flow,d,cpu,order,_ = self.frame(7184)
        with patch.object(cpu.torch.ops.npu,"npu_swiglu",side_effect=RuntimeError("stop")):
            with self.assertRaisesRegex(RuntimeError,"stop"):
                flow.compute(cpu.torch,d,cpu.ar,cpu.norm,order,1920,cpu.comm)
        self.assertEqual(sum(name=="ar" for name,_,_ in cpu.calls),4)
        self.assertEqual(cpu.main.clock,cpu.comm.clock)
        self.assertIs(cpu.active,cpu.main)


if __name__=="__main__":
    unittest.main()
