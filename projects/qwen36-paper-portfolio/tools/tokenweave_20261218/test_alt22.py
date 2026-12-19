"""CPU contract checks for three owner-stream residual tensors and their verifier."""
from copy import deepcopy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import alt22_replay as probe
import paper21_tests as fixtures
import test_live
from test_weave import CPU, Event, check_bits, inputs
import tri21_deploy


class Edge(unittest.TestCase):
    def setUp(self):
        patched = patch.object(fixtures,"probe",probe)
        patched.start()
        self.addCleanup(patched.stop)
        fixtures.TestReplay.setUp(self)
        self.root = self.path.parent/"tw21tl"
        tri21_deploy.deploy(self.path,self.root,True)
        self.programs,self.hashes = probe.variants()
        self.b = self.programs["pieces"]
        self.flow = ModuleType("tw_lean")
        self.flow.__dict__.update(self.b.__globals__)
        self.live = ModuleType("tw_live")
        src = probe.flow.render_live((self.root/"tw_live.py").read_bytes())
        with patch.dict(sys.modules,{"tw_lean":self.flow}):
            exec(compile(src,"<alt22 live>","exec"),self.live.__dict__)

    def test_hash_and_plan(self):
        self.assertEqual(self.hashes["three"],probe.flow.INPUT_SHA)
        self.assertEqual(self.hashes["pieces"],
                         "bb5a966e8f73514189bb654124d3f8f33653ac382bca25b27009bd9e0a8b258d")
        for fn,name in ((probe.flow.render,"tw_lean.py"),(probe.flow.render_live,"tw_live.py")):
            with self.assertRaises(ValueError):
                fn((self.path/name).read_bytes())
        stub = dict(pin="previous", sources={n:probe.sha(probe.HERE/n)
                                           for n in ("depth_replay.py","depth_owner.sh")})
        with patch.object(probe.base,"plan",return_value=(stub, [])):
            plan,_ = probe.plan(self.path)
        self.assertEqual(set(plan["sources"]),{"alt22_flow.py","alt22_replay.py","alt22_owner.sh",
                         "paper21_replay.py","alt_edge.py","depth_replay.py","depth_owner.sh"})
        self.assertEqual(plan["tri_deployment"],probe.TRI)
        self.assertEqual(plan["compute_sha256"],self.hashes)
        self.assertEqual(plan["piece_rows"]["7722"],[2688,2688,2346])
        self.assertEqual(plan.pop("pin"),probe.identity(plan))
        (self.root/"tw_live.py").write_bytes(b"drift")
        with self.assertRaisesRegex(RuntimeError,"drift"):
            probe.variants()

    def test_verify_failure_fence_and_wrong_consumer(self):
        d = inputs(80)
        cpu = CPU(d)
        k = probe.width(80)
        order = self.flow.indices(torch,"cpu",80,k)
        result = self.b(cpu.torch,dict(d,packed_out=True),cpu.ar,cpu.norm,order,k,cpu.comm)
        edge = result["res2"]
        cpu.calls.clear()
        for stream,mapping,cut in ((cpu.main,order,k),(cpu.comm,tuple(list(order)),k),
                                   (cpu.comm,order,k+12),(None,order,k)):
            with self.assertRaises(ValueError):
                self.b(cpu.torch,dict(d,res=edge,packed_in=True),cpu.ar,cpu.norm,mapping,cut,stream)
        self.assertFalse(cpu.calls)
        def fail(chunks):
            self.assertIs(chunks,edge.chunks)
            cpu.active.clock += 3
            raise RuntimeError("cat failed after reading")
        cpu.torch.cat = fail
        with self.assertRaisesRegex(RuntimeError,"cat failed"):
            self.flow.logical_residual(cpu.torch,edge,cpu.comm,order,k)
        self.assertEqual(cpu.calls,[("wait",cpu.comm,cpu.main.clock)])
        self.assertIs(cpu.active,cpu.main)

    def test_exact_native_and_ownership_all_frames(self):
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,original_threads)
        torch.set_num_threads(1)
        for _,layer,n in probe.runner.FRAMES:
            d = inputs(n,5 if layer%2 else 6)
            cpu = CPU(d)
            k = probe.width(n)
            idx,inv = order = self.flow.indices(torch,"cpu",n,k)
            reference = self.control.compute(cpu.torch,d,cpu.ar,cpu.norm)
            produced = []
            def capture(x,r,w):
                self.assertIs(cpu.active,cpu.comm)
                h,res = cpu.norm(x,r,w)
                if w is d["w2"]:
                    produced.append(res)
                return h,res
            out = self.b(cpu.torch,dict(d,packed_out=True),cpu.ar,capture,order,k,cpu.comm)
            edge = out["res2"]
            self.assertEqual(len(produced),3)
            for x,y in zip(produced,edge.chunks):
                self.assertIs(x,y)
            self.assertEqual(len(cpu.comm.waits),7)
            logical = self.flow.logical_residual(cpu.torch,edge,cpu.comm,order,k)
            self.assertEqual(len(cpu.comm.waits),8)
            check_bits(self,dict(out,res2=logical),reference)
            aliases = []
            def consume(x,r,w):
                self.assertIs(cpu.active,cpu.comm)
                if w is d["w1"]:
                    self.assertIs(r,produced[len(aliases)])
                    aliases.append(r)
                return cpu.norm(x,r,w)
            last = self.b(cpu.torch,dict(d,res=edge,packed_in=True),cpu.ar,consume,order,k,cpu.comm)
            ref2 = self.control.compute(cpu.torch,dict(d,res=reference["res2"]),cpu.ar,cpu.norm)
            self.assertEqual(len(aliases),3)
            check_bits(self,last,ref2)

    def test_real_63_layer_handoff(self):
        for verify,inject in ((True,False),(False,False),(True,True)):
            layers = [inputs(80,5+(i%2)) for i in range(63)]
            cpu,orig,fn = test_live.fixture(layers[0],verify)
            graph = test_live.Graph(fn)
            mapping = {d["wo"].data_ptr():(i,d["wup"].data_ptr(),d["wd"].data_ptr(),d["wq"])
                       for i,d in enumerate(layers)}
            k = probe.width(80)
            order = self.flow.indices(torch,"cpu",80,k)
            block = self.live.Block(cpu.torch,orig.group,mapping,80,order,k,cpu.comm,verify)
            previous = layers[0]["res"]
            def submit(t,d,*rest):
                nonlocal previous
                self.assertIs(d["res"],previous)
                out = self.b(t,d,*rest)
                previous = out["res2"]
                if inject and block.layer==19:
                    previous.chunks[1].view(torch.int16)[0,1] ^= 1
                return out
            self.flow.compute = submit
            r = previous
            for d in layers:
                cpu.d = d
                expected = fn(dict(d,res=r))
                r = expected["res2"]
            def forward():
                r = layers[0]["res"]
                for d in layers:
                    cpu.d = d
                    got = graph.fx_run_eagerly(dict(d,res=r))
                    r = got["res2"]
                return got
            waits,joins = [],[]
            def cat(xs):
                self.assertIs(cpu.active,cpu.main)
                joins.append(len(xs))
                return torch.cat(xs)
            cpu.torch.cat = cat
            with patch.object(Event,"synchronize",lambda ev:waits.append(ev),create=True):
                result = block.run(test_live.Graph,forward)
            self.assertEqual((block.alt_links,block.pending_alt),(62,None))
            self.assertEqual(len(waits),0 if verify else 61)
            self.assertEqual(len(joins),63*2+1+(62 if verify else 0))
            self.assertTrue(all(x==3 for x in joins))
            self.assertEqual(len(block.flags),189 if verify else 0)
            if inject:
                self.assertEqual([bool(x) for x in block.flags].index(False),19*3)
            else:
                check_bits(self,result,expected)
                self.assertTrue(all(block.flags))

    def test_tp4_replay_counts_peak_cut_and_verification_outside_timer(self):
        d = inputs(80)
        cpu = CPU(d)
        t = cpu.torch
        for key in ("long","tensor","int32","int16","bfloat16","isfinite","stack"):
            setattr(t,key,getattr(torch,key))
        d.update(self.control.compute(t,d,cpu.ar,cpu.norm))
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda:None
        cpu.memory_allocated = lambda:100
        cpu.max_memory_allocated = lambda:400
        active = False
        votes,collectives,loads,joins = [],[],[],[]
        def ar(x):
            if x.dtype==torch.int32:
                self.assertFalse(active)
                votes.append(int(x.item()))
                x.mul_(4)
            else:
                self.assertTrue(active)
                collectives.append(len(x))
                x.mul_(2)
        def select(x,dim,ids):
            if x is d["res"]:
                self.assertFalse(active)
                loads.append((cpu.active,len(ids)))
            return torch.index_select(x,dim,ids)
        def cat(xs):
            if active:
                joins.append(len(xs))
            return torch.cat(xs)
        t.index_select,t.cat = select,cat
        dist = SimpleNamespace(all_reduce=ar,barrier=lambda:None)
        inner = probe.base.burst
        def burst(t,call,depth,retain):
            nonlocal active
            active = True
            joins.clear()
            collectives.clear()
            saved,elapsed = inner(t,call,depth,retain)
            active = False
            self.assertEqual(collectives,probe.geometry(80)*2*probe.BURST)
            three = torch.is_tensor(saved[-1]["res2"])
            self.assertEqual(joins,[3]*(3 if three else 2)*probe.BURST)
            return saved,elapsed
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
             patch.object(Event,"elapsed_time",lambda self,other:other.time-self.time,create=True), \
             patch.object(probe.base,"burst",burst):
            row = probe.test_frame(t,dist,d,cpu.comm,cpu.norm)
        self.assertEqual(loads,[(cpu.main,80)]+[(cpu.comm,n) for n in probe.geometry(80)])
        self.assertEqual(votes,[1]*(2*(1+probe.N)))
        row.update(step=17,layer=3,rows=80)
        geom = (17,3,80)
        workers = [deepcopy(row) for _ in range(4)]
        info = probe.summarize(geom,workers,self.hashes)
        self.assertIn("paired_wall_ms_saved",info["comparisons"]["pieces_vs_three"])
        self.assertEqual(info["arms"]["pieces"]["peak_bytes"],300)
        workers[3]["cut"] = 48
        with self.assertRaisesRegex(RuntimeError,"coverage"):
            probe.summarize(geom,workers,self.hashes)


if __name__=="__main__":
    unittest.main()
