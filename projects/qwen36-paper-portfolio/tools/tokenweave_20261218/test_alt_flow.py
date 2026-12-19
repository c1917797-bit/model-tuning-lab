"""CPU BF16 handoff and event tests for the rendered ALT residual flow."""
import hashlib
import os
from types import ModuleType
import unittest
from unittest.mock import patch

import torch

import alt_flow
import lean_depth
from test_weave import CPU, check_bits, inputs


RENDERED = "730ca8814778d49559b49aa0f9d44a2c937a8df12f43168debf6e693a6a81fbb"


def load(source):
    mod = ModuleType("tw_lean")
    with patch.dict(os.environ):
        os.environ.pop("Q38_TW_RESTORE",None)
        exec(compile(source,"tw_lean.py","exec"),mod.__dict__)
    return mod


class Flow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = lean_depth.HERE
        cls.source = lean_depth.render(root,root/"tw_lean.py",6,6)["tw_lean.py"]
        cls.output = alt_flow.render(cls.source)
        cls.old = load(cls.source)
        cls.new = load(cls.output)

    def test_exact_hash_and_restore_lock(self):
        self.assertEqual(hashlib.sha256(self.output).hexdigest(),RENDERED)
        self.assertEqual(self.new.RESTORE,"select")
        for changed in (self.output,self.source+b"\n",self.source.replace(b"\n",b"\r\n")):
            with self.assertRaises(ValueError):
                alt_flow.render(changed)
        with patch.dict(os.environ,Q38_TW_RESTORE="copy"),self.assertRaises(ValueError):
            exec(compile(self.output,"tw_lean.py","exec"),{})

    def test_four_flag_combinations(self):
        for n,k,width in ((72,36,5),(80,44,7),(81,48,7)):
            d = inputs(n,width)
            idx,inv = order = self.new.indices(torch,"cpu",n,k)
            native = CPU(d).compute()
            for use_stream in (False,True):
                for packed_in in (False,True):
                    for packed_out in (False,True):
                        res = d["res"].index_select(0,idx) if packed_in else d["res"]
                        keep = res.clone()
                        args = dict(d,res=res,packed_in=packed_in,packed_out=packed_out)
                        cpu = CPU(args)
                        ops,aliases = [],[]
                        def select(x,dim,ids):
                            ops.append("restore" if ids is inv else "gather")
                            return torch.index_select(x,dim,ids)
                        def join(xs):
                            ops.append("cat")
                            return torch.cat(xs)
                        def norm(y,r,w):
                            if w is d["w1"]:
                                aliases.append(r.untyped_storage().data_ptr()==res.untyped_storage().data_ptr())
                            return cpu.norm(y,r,w)
                        cpu.torch.index_select,cpu.torch.cat = select,join
                        stream = cpu.comm if use_stream else None
                        got = self.new.compute(cpu.torch,args,cpu.ar,norm,order,k,stream)
                        self.assertEqual(list(got),["res2","norm2","q"])
                        self.assertEqual(aliases,[packed_in]*2)
                        self.assertEqual(ops,["gather"]*(2 if packed_in else 4)+
                                         ["cat","restore","cat","restore","cat"]+
                                         ([] if packed_out else ["restore"]))
                        self.assertTrue(got["res2"].is_contiguous())
                        self.assertTrue(torch.equal(keep,res))
                        if packed_out:
                            expected = native["res2"].index_select(0,idx)
                            self.assertTrue(torch.equal(expected,got["res2"]))
                            got["res2"] = got["res2"].index_select(0,inv)
                        check_bits(self,got,native)
                        self.assertEqual(cpu.main.waits,[6,9,16,23] if use_stream else [])
                        self.assertEqual(cpu.comm.waits,[3,6,13,20,26,26] if use_stream else [])

    def test_63_layers_without_intermediate_restore(self):
        for n,k in ((80,44),(81,48)):
            d = inputs(n)
            idx,inv = order = self.new.indices(torch,"cpu",n,k)
            ctrl,alt = CPU(d),CPU(d)
            native = packed = d["res"]
            for layer in range(63):
                # Vary row content on each call without involving Attention or state.
                common = dict(d,x=d["x"].roll(layer,0))
                ref = self.old.compute(ctrl.torch,dict(common,res=native),ctrl.ar,ctrl.norm,
                                       order,k,ctrl.comm)
                inp = dict(common,res=packed,packed_in=layer>0,packed_out=layer<62)
                out = self.new.compute(alt.torch,inp,alt.ar,alt.norm,order,k,alt.comm)
                native,packed = ref["res2"],out["res2"]
                logical = packed.index_select(0,inv) if layer<62 else packed
                check_bits(self,dict(out,res2=logical),ref)
            self.assertTrue(torch.equal(native,packed))
            self.assertEqual(ctrl.main.waits,alt.main.waits)
            self.assertEqual(ctrl.comm.waits,alt.comm.waits)
            self.assertEqual([x[0] for x in ctrl.calls],[x[0] for x in alt.calls])

    def test_release_follows_each_last_read_and_failure_does_not_retry(self):
        for fail in (False,True):
            d = inputs(80)
            idx,inv = order = self.new.indices(torch,"cpu",80,44)
            cpu = CPU(d)
            args = dict(d,res=d["res"].index_select(0,idx),packed_in=True,packed_out=True)
            joins = []
            def join(xs):
                self.assertIs(cpu.active,cpu.main)
                cpu.main.clock += 1
                joins.append(cpu.main.clock)
                if fail and len(joins)==3:
                    raise RuntimeError("cat failure")
                return torch.cat(xs)
            cpu.torch.cat = join
            def run():
                return self.new.compute(cpu.torch,args,cpu.ar,cpu.norm,order,44,cpu.comm)
            if fail:
                with self.assertRaisesRegex(RuntimeError,"cat failure"):
                    run()
                self.assertEqual(cpu.comm.waits[-1],cpu.main.clock)
                self.assertEqual(len(cpu.main.waits),5)
            else:
                run()
                self.assertEqual(cpu.comm.waits[-2:],[joins[0],joins[2]])
            self.assertEqual(sum(name=="ar" for name,*_ in cpu.calls),4)
            self.assertIs(cpu.active,cpu.main)

    def test_invalid_flags_rejected_before_first_collective(self):
        d = inputs(80)
        order = self.new.indices(torch,"cpu",80,44)
        cpu = CPU(d)
        for args,split,trace in ((dict(packed_in=1),order,False),
                                 (dict(packed_out="False"),order,False),
                                 (dict(packed_out=True),None,False),
                                 (dict(packed_in=True),order,True),
                                 (dict(packed_in=True,res=d["res"].T.contiguous().T),order,False)):
            with self.assertRaises(ValueError):
                self.new.compute(cpu.torch,dict(d,**args),cpu.ar,cpu.norm,split,44,cpu.comm,trace)
        self.assertFalse(cpu.calls)

    def test_default_native_and_trace_unchanged(self):
        d = inputs(80)
        order = self.new.indices(torch,"cpu",80,44)
        for split,trace in ((None,False),(order,True),(order,False)):
            cpu = CPU(d)
            ref = self.old.compute(cpu.torch,d,cpu.ar,cpu.norm,split,44,None,trace)
            got = self.new.compute(cpu.torch,d,cpu.ar,cpu.norm,split,44,None,trace)
            self.assertEqual(list(ref),list(got))
            check_bits(self,got,ref)


if __name__=="__main__":
    unittest.main()
