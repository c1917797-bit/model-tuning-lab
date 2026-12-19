"""CPU BF16, ownership, failure and TP4 protocol checks for tail21."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

import paper21_tests as fixtures
import tail21_replay as replay
import test_live
from test_lean_variant import load
from test_weave import CPU, Event, check_bits, inputs


class Tail(unittest.TestCase):
    def setUp(self):
        patched = patch.object(fixtures, "probe", replay)
        patched.start()
        self.addCleanup(patched.stop)
        fixtures.TestReplay.setUp(self)
        self.programs, self.hashes = replay.variants()
        self.run_tail = self.programs["tail_restore"]

    def test_hash_frame_coverage_and_gate(self):
        self.assertEqual(self.hashes["alt"], replay.flow.INPUT_SHA)
        self.assertEqual(self.hashes["tail_restore"],
                         "3ed332ce8c22eb8c3e1c6aeb17623369fa437543c7d4d8f579a1d2f2e80c4a2f")
        self.assertEqual(replay.ARMS, ("alt","tail_restore"))
        with self.assertRaises(ValueError):
            replay.flow.render((self.parent/"tw_lean.py").read_bytes())
        with self.assertRaises(ValueError):
            replay.protocol(Path(__file__))
        for key in replay.FIELDS:
            row = fixtures.TestReplay.simulate(self,key)
            self.assertFalse(row.get("complete"))
            self.assertEqual(row["trace"]["tail_restore"]["failed"][2],[key])
        row = fixtures.TestReplay.simulate(self)
        geom = (17,3,80)
        row.update(step=17,layer=3,rows=80)
        workers = [deepcopy(row) for _ in range(4)]
        info = replay.summarize(geom,workers,self.hashes)
        self.assertIn("paired_wall_ms_saved",info["comparisons"]["tail_restore_vs_alt"])
        self.assertEqual(info["arms"]["tail_restore"]["peak_bytes"],400)
        self.assertEqual(len(row["samples"]),14)
        workers[-1]["samples"][-1]["values"]["tail_restore"]["failed"] = [["q"]]
        with self.assertRaises(RuntimeError):
            replay.summarize(geom,workers,self.hashes)

    def test_plan_and_serial_control(self):
        stub = dict(pin="previous", sources={n:replay.sha(replay.HERE/n)
                                           for n in ("depth_replay.py","depth_owner.sh")})
        with patch.object(replay.base,"plan",return_value=(stub, [])):
            plan,_ = replay.plan(self.path)
        self.assertEqual(set(plan["sources"]),{"tail21_flow.py","tail21_replay.py",
                         "tail21_owner.sh","paper21_replay.py","alt_edge.py",
                         "depth_replay.py","depth_owner.sh"})
        self.assertEqual(plan["compute_sha256"],self.hashes)
        self.assertEqual(plan["sources"]["paper21_replay.py"],replay.PROTOCOL)
        self.assertEqual(plan.pop("pin"),replay.identity(plan))
        d = inputs(80)
        order = self.control.indices(torch,"cpu",80,44)
        for split,trace in ((None,False),(order,True),(order,False)):
            outputs = []
            for fn in self.programs.values():
                cpu = CPU(d)
                outputs.append(fn(cpu.torch,d,cpu.ar,cpu.norm,split,44,None,trace))
            check_bits(self,outputs[1],outputs[0])

    def test_memory_and_dependency_order(self):
        new = torch.Tensor.new_empty
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,original_threads)
        torch.set_num_threads(1)
        for n in (7184,7200,7722,7218):
            k = ((n+23)//24)*12
            idx,inv = order = self.control.indices(torch,"cpu",n,k)
            for packed_in,packed_out in ((False,True),(True,True),(True,False),(False,False)):
                d = inputs(n)
                if packed_in:
                    d["res"] = d["res"].index_select(0,idx)
                d.update(packed_in=packed_in,packed_out=packed_out)
                ref = CPU(d)
                expected = self.programs["alt"](ref.torch,d,ref.ar,ref.norm,order,k,ref.comm)
                cpu = CPU(d)
                allocated,ops = [],[]
                def alloc(t,*a,**kw):
                    self.assertIs(cpu.active,cpu.main)
                    result = new(t,*a,**kw)
                    allocated.append((result.data_ptr(),len(cpu.comm.waits)))
                    return result
                def cat(xs,*,out=None):
                    ops.append(("cat",cpu.active,out.data_ptr() if out is not None else None))
                    cpu.active.clock += 2
                    return torch.cat(xs,out=out)
                def gather(x,dim,ids,*,out=None):
                    if ids is inv:
                        ops.append(("restore",cpu.active,out.data_ptr() if out is not None else None))
                        cpu.active.clock += 2
                    return torch.index_select(x,dim,ids,out=out)
                cpu.torch.cat,cpu.torch.index_select = cat,gather
                with patch.object(torch.Tensor,"new_empty",alloc), \
                     patch.object(torch.Tensor,"record_stream",side_effect=AssertionError("lease")):
                    got = self.run_tail(cpu.torch,d,cpu.ar,cpu.norm,order,k,cpu.comm)
                check_bits(self,got,expected)
                norm,res = got["norm2"].data_ptr(),got["res2"].data_ptr()
                self.assertEqual(allocated,[(norm,3),(res,3)])
                self.assertNotEqual(norm,res)
                r = ([("cat",cpu.comm,res)] if packed_out else
                     [("cat",cpu.comm,None),("restore",cpu.comm,res)])
                self.assertEqual(ops,r+[("cat",cpu.comm,None),("restore",cpu.comm,norm),
                                        ("cat",cpu.main,None),("restore",cpu.main,None)])
                self.assertEqual([x[2] for x in cpu.calls if x[0]=="wq"],[k,n-k])
                self.assertEqual(cpu.main.waits,[6,9,16,23,29 if packed_out else 31])
                self.assertEqual(cpu.comm.waits,[3,6,13,20,26])
                self.assertEqual(cpu.main.clock,max(30,cpu.comm.clock))
                self.assertEqual(sum(r[0]=="ar" for r in cpu.calls),4)

    def test_abort_fences_both_sides_without_replay(self):
        d = inputs(80)
        order = self.control.indices(torch,"cpu",80,44)
        for failure in ("res2","norm2","q0","q1","final"):
            cpu = CPU(d)
            def stop():
                raise RuntimeError("operator failure")
            def cat(xs,*,out=None):
                if out is not None and failure=="res2":
                    stop()
                return torch.cat(xs,out=out)
            def select(x,dim,ids,*,out=None):
                if ids is order[1] and failure==("norm2" if out is not None else "final"):
                    stop()
                return torch.index_select(x,dim,ids,out=out)
            def linear(x,w):
                if w is d["wq"] and failure==("q0" if len(x)==44 else "q1"):
                    stop()
                return cpu.linear(x,w)
            cpu.torch.nn.functional.linear = linear
            cpu.torch.cat,cpu.torch.index_select = cat,select
            with self.assertRaisesRegex(RuntimeError,"operator failure"):
                self.run_tail(cpu.torch,dict(d,packed_out=True),cpu.ar,cpu.norm,order,44,cpu.comm)
            self.assertIs(cpu.active,cpu.main)
            self.assertEqual(sum(r[0]=="ar" for r in cpu.calls),4)
            self.assertEqual([r[:2] for r in cpu.calls[-2:]],[("wait",cpu.main),("wait",cpu.comm)])
            self.assertEqual(cpu.comm.waits[-1],cpu.main.clock)

    def test_real_alt_block_62_edges_and_injected_q_error(self):
        # Exercise the unchanged ALT owner class against the actual generated
        # compute function, with CPU tensor widths and simulated device events.
        import sys
        from types import ModuleType
        flow = ModuleType("tw_lean")
        flow.compute = self.run_tail
        with patch.dict(sys.modules,{"tw_lean":flow}), patch.object(sys,"dont_write_bytecode",True):
            live = load(self.path/"tw_live.py")
        for verify,inject in ((True,False),(False,False),(True,True)):
            layers = [inputs(80,5+(i%2)) for i in range(63)]
            cpu,orig,fn = test_live.fixture(layers[0],verify)
            graph = test_live.Graph(fn)
            mapping = {d["wo"].data_ptr():(i,d["wup"].data_ptr(),d["wd"].data_ptr(),d["wq"])
                       for i,d in enumerate(layers)}
            block = live.Block(cpu.torch,orig.group,mapping,80,orig.order,44,cpu.comm,verify)
            def tapped(*args):
                result = self.run_tail(*args)
                if inject and block.layer==19:
                    result["q"].view(torch.int16)[0,1] ^= 1
                return result
            flow.compute = tapped
            residual = layers[0]["res"]
            for layer in layers:
                cpu.d = layer
                expected = fn(dict(layer,res=residual))
                residual = expected["res2"]
            cpu.calls.clear()
            def forward():
                r = layers[0]["res"]
                for layer in layers:
                    cpu.d = layer
                    output = graph.fx_run_eagerly(dict(layer,res=r))
                    r = output["res2"]
                return output
            waits = []
            with patch.object(Event,"synchronize",lambda e:waits.append(e),create=True):
                got = block.run(test_live.Graph,forward)
            check_bits(self,got,expected)
            self.assertEqual((block.alt_links,block.pending_alt),(62,None))
            self.assertEqual(len(waits),0 if verify else 61)
            self.assertEqual(len(block.flags),189 if verify else 0)
            self.assertEqual([i for i,v in enumerate(block.flags) if not bool(v)],
                             [19*3+2] if inject else [])
            self.assertEqual(sum(x[0]=="wq" for x in cpu.calls),63*(3 if verify else 2))


if __name__=="__main__":
    unittest.main()
