"""Offline checks for a three-piece ALT chain. Logical event time only."""
from copy import deepcopy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import paper21_tests as fixtures
import test_live
from test_lean_variant import load
from test_weave import CPU, Event, check_bits, inputs
import tri21_replay as probe


class Three(unittest.TestCase):
    def setUp(self):
        patched = patch.object(fixtures, "probe", probe)
        patched.start()
        self.addCleanup(patched.stop)
        fixtures.TestReplay.setUp(self)
        self.programs,self.hashes = probe.variants()
        self.fn = self.programs["three"]
        self.tri = self.fn.__globals__

    def test_pins_and_plan(self):
        self.assertEqual(self.hashes["alt"],probe.flow.INPUT_SHA)
        self.assertEqual(self.hashes["three"],
                         "390dc1d4b65905eab281e0fc56f2d5cfe7d8a586a386ec677566576137cb44b7")
        with self.assertRaises(ValueError):
            probe.flow.render((self.parent/"tw_lean.py").read_bytes())
        stub = dict(pin="previous", sources={n:probe.sha(probe.HERE/n)
                                           for n in ("depth_replay.py","depth_owner.sh")})
        with patch.object(probe.base,"plan",return_value=(stub, [])):
            plan,_ = probe.plan(self.path)
        self.assertEqual(set(plan["sources"]),{"tri21_flow.py","tri21_replay.py",
                         "tri21_owner.sh","paper21_replay.py","alt_edge.py",
                         "depth_replay.py","depth_owner.sh"})
        self.assertEqual(plan["compute_sha256"],self.hashes)
        self.assertEqual(plan["sources"]["paper21_replay.py"],probe.PROTOCOL)
        self.assertEqual(plan["residual_boundary"],"logical_to_logical_both_reorders_timed")
        self.assertEqual([x["three"] for x in plan["piece_rows"].values()],
                         [[2304,2304,2576],[2304,2304,2592],[2688,2688,2346],[2304,2304,2610]])
        self.assertEqual(plan.pop("pin"),probe.identity(plan))

    def test_exact_zone_boundaries(self):
        # Check mathematical zone membership at the first and last column
        # of each row. Crossing rows must also keep the exact fractional
        # boundary and hence every column within the row.
        for n in (7168,7184,7200,7218,7486,7488,7722,8064):
            sizes = probe.layouts(n)["three"]
            k = sizes[0]
            self.assertEqual(k%384,0)
            rows,inv = self.tri["permutations"](n,k)
            self.assertEqual([rows[i] for i in inv],list(range(n)))
            self.assertNotEqual(rows,self.control.permutations(n,((n+23)//24)*12)[0])
            start = 0
            for count in sizes:
                for pos,r in enumerate(rows[start:start+count]):
                    zone = r*12//n
                    self.assertEqual(pos*12//count,zone)
                    self.assertEqual(((r+1)*12-1)//n,((pos+1)*12-1)//count)
                    if (r+1)*12>(zone+1)*n:
                        self.assertEqual((zone+1)*n-12*r,(zone+1)*count-12*pos)
                        self.assertEqual(start,2*k)
                start += count
            self.assertEqual(start,n)
        for k in (0,10,3600):
            with self.assertRaises(ValueError):
                self.tri["permutations"](7200,k)

    def test_real_rows_and_queue(self):
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,original_threads)
        torch.set_num_threads(1)
        for _,layer,n in probe.runner.FRAMES:
            k = probe.flow.width(n)
            idx,inv = order = self.tri["indices"](torch,"cpu",n,k)
            d = inputs(n,5 if layer%2 else 6)
            cpu = CPU(d)
            ref = self.control.compute(cpu.torch,d,cpu.ar,cpu.norm)
            packed = d["res"].index_select(0,idx)
            args = dict(d,res=packed,packed_in=True,packed_out=True)
            offsets = []
            def norm(y,r,w):
                if w is d["w1"]:
                    self.assertEqual(r.untyped_storage().data_ptr(),packed.untyped_storage().data_ptr())
                    offsets.append(r.storage_offset())
                return cpu.norm(y,r,w)
            cpu.calls.clear()
            got = self.fn(cpu.torch,args,cpu.ar,norm,order,k,cpu.comm)
            self.assertEqual(offsets,[0,4*k,8*k])
            self.assertTrue(got["res2"].is_contiguous())
            check_bits(self,dict(got,res2=got["res2"].index_select(0,inv)),ref)
            sizes = [k,k,n-2*k]
            for op in ("wo","wup","wd","wq"):
                self.assertEqual([m for name,_,m in cpu.calls if name==op],sizes)
            self.assertEqual([m for name,_,m in cpu.calls if name=="ar"],sizes*2)
            self.assertEqual(len(cpu.main.waits),6)
            self.assertEqual(len(cpu.comm.waits),8)
            self.assertEqual(cpu.comm.waits[-2:],[cpu.main.clock]*2)

    def test_abort_fences_without_retry(self):
        d = inputs(80)
        k = probe.flow.width(80)
        order = self.tri["indices"](torch,"cpu",80,k)
        for fail_at in (1,3,4,6):
            cpu = CPU(d)
            def ar(x):
                y = cpu.ar(x)
                if sum(name=="ar" for name,*_ in cpu.calls)==fail_at:
                    raise RuntimeError("rejected collective")
                return y
            with self.assertRaisesRegex(RuntimeError,"rejected collective"):
                self.fn(cpu.torch,d,ar,cpu.norm,order,k,cpu.comm)
            self.assertEqual(sum(name=="ar" for name,*_ in cpu.calls),fail_at)
            self.assertEqual([r[:2] for r in cpu.calls[-2:]],[("wait",cpu.main),("wait",cpu.comm)])

    def test_whole_block_reuses_exact_residual(self):
        flow = ModuleType("tw_lean")
        with patch.dict(sys.modules,{"tw_lean":flow}), patch.object(sys,"dont_write_bytecode",True):
            live = load(self.path/"tw_live.py")
        k = probe.flow.width(80)
        order = self.tri["indices"](torch,"cpu",80,k)
        for verify in (True,False):
            layers = [inputs(80,5+(i%2)) for i in range(63)]
            cpu,orig,fn = test_live.fixture(layers[0],verify)
            graph = test_live.Graph(fn)
            mapping = {d["wo"].data_ptr():(i,d["wup"].data_ptr(),d["wd"].data_ptr(),d["wq"])
                       for i,d in enumerate(layers)}
            block = live.Block(cpu.torch,orig.group,mapping,80,order,k,cpu.comm,verify)
            prev = layers[0]["res"]
            def tapped(t,d,*rest):
                nonlocal prev
                self.assertIs(d["res"],prev)
                self.assertEqual((d["packed_in"],d["packed_out"]),
                                 (block.layer>0,block.layer<62))
                result = self.fn(t,d,*rest)
                prev = result["res2"]
                return result
            flow.compute = tapped
            residual = layers[0]["res"]
            for layer in layers:
                cpu.d = layer
                expected = fn(dict(layer,res=residual))
                residual = expected["res2"]
            def forward():
                r = layers[0]["res"]
                for layer in layers:
                    cpu.d = layer
                    output = graph.fx_run_eagerly(dict(layer,res=r))
                    r = output["res2"]
                return output
            with patch.object(Event,"synchronize",lambda e:None,create=True):
                got = block.run(test_live.Graph,forward)
            check_bits(self,got,expected)
            self.assertEqual((block.alt_links,block.pending_alt),(62,None))
            self.assertEqual([bool(x) for x in block.flags],[True]*189 if verify else [])

    def simulate(self, corrupt=False):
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
        votes,collectives,loads = [],[],[]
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
            self.assertTrue(active)
            loads.append((x is d["res"],x.size(1),ids.tolist()))
            return torch.index_select(x,dim,ids)
        t.index_select = select
        dist = SimpleNamespace(all_reduce=ar,barrier=lambda:None)
        inner = probe.base.burst
        def burst(t,call,depth,retain):
            nonlocal active
            active = True
            loads.clear()
            collectives.clear()
            saved,elapsed = inner(t,call,depth,retain)
            active = False
            pieces = len(collectives)//(2*probe.BURST)
            arm = "alt" if pieces==2 else "three"
            sizes = probe.layouts(80)[arm]
            self.assertEqual(collectives,sizes*2*probe.BURST)
            idx,inv = self.programs[arm].__globals__["permutations"](80,sizes[0])
            self.assertEqual(len(loads),probe.BURST*(4+pieces))
            for i in range(probe.BURST):
                j=i*(4+pieces)
                self.assertEqual(loads[j],(True,4,idx))
                self.assertEqual(loads[j+3+pieces],(False,4,inv))
            if corrupt and len(votes)==1:
                saved[3]["res2"].view(torch.int16)[1,1] ^= 1
            return saved,elapsed
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
             patch.object(Event,"elapsed_time",lambda self,other:other.time-self.time,create=True), \
             patch.object(probe.base,"burst",burst):
            return probe.test_frame(t,dist,d,cpu.comm,cpu.norm)

    def test_both_packs_and_inverse_timed_and_corruption_rejected(self):
        failed = self.simulate(True)
        self.assertEqual(failed["samples"],[])
        self.assertEqual(failed["trace"]["three"]["failed"][3],["res2"])
        row = self.simulate()
        row.update(step=17,layer=3,rows=80)
        geom = (17,3,80)
        workers = [deepcopy(row) for _ in range(4)]
        info = probe.summarize(geom,workers,self.hashes)
        self.assertIn("paired_wall_ms_saved",info["comparisons"]["three_vs_alt"])
        self.assertEqual(info["piece_rows"],probe.layouts(80))
        workers[3]["piece_rows"]["three"] = [40,40]
        with self.assertRaisesRegex(RuntimeError,"piece rows"):
            probe.summarize(geom,workers,self.hashes)


if __name__=="__main__":
    unittest.main()
