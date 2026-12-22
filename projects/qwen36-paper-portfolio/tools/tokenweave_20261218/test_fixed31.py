"""Synthetic CPU controls for the optional probe. No device or model evidence."""
from copy import deepcopy
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

import fixed31 as f
import open28
import q32free27
import torch as t


class Routing(unittest.TestCase):
    def test_composed_site(self):
        for source in (open28,q32free27):
            body=f.render(source.render("1"*64))
            self.assertEqual(body.count(b"result=op(*args,**kwargs)"),2)
            self.assertEqual(body.count(b"out=tn.npu_fused_infer_attention_score.out("),1)
            self.assertIn(b'cells["serial"].cell_contents!=823',body)
            self.assertIn(b"physical(rank)==rank+2",body)
            self.assertIn(b"and t.distributed.get_world_size()==4",body)
            self.assertIn(b"_FOCUS31=(3, 7, 43)",body)
            self.assertIn(b"_OBSERVED31=222543872",body)
            start=body.index(b"def fia(*args,**kwargs):")
            seq=[body.index(x,start) for x in (b"result=op(*args,**kwargs)",
                  b"cell=_exit31",b'_fixed_run31(t,tn,kwargs',b"return result")]
            self.assertEqual(sorted(seq),seq)
            self.assertNotIn(b"_shadow30(",body)
            self.assertNotIn(b"empty_cache(",body)


class Replay(unittest.TestCase):
    def setUp(self):
        threads=t.get_num_threads()
        t.set_num_threads(1)
        self.addCleanup(t.set_num_threads,threads)
        m=self.m=ModuleType("cpu_site")
        exec(f.render(q32free27.render("1"*64)),m.__dict__)
        # 64 bytes instead of 212 MiB for unit tests. Only the local module
        # copy is changed, never the serialized code or a device receipt.
        m._OBSERVED31=64
        self.stream=NS(stream_id=81)
        self.free=100
        self.extra=0
        api=NS(current_stream=lambda:self.stream,current_device=lambda:1,
               mem_get_info=lambda i:(self.free*f.MIB,32768*f.MIB),
               memory_reserved=lambda i:560*f.MIB,
               memory_allocated=lambda i:202*f.MIB+self.extra,
               memory_stats=lambda i:{"inactive_split_bytes.all.current":18*f.MIB},
               is_current_stream_capturing=lambda:False)
        p=patch.object(t,"npu",api,create=True)
        p.start()
        self.addCleanup(p.stop)
        self.pair=t.ones((3,2,128,256),dtype=t.bfloat16)
        q=t.ones((25,6,256),dtype=t.bfloat16)
        self.kw=dict(query=q,key=self.pair[:,0],value=self.pair[:,1],
                     atten_mask=t.zeros((2048,2048),dtype=t.bool),
                     block_table=t.zeros((15,260),dtype=t.int32),num_heads=6,
                     num_key_value_heads=1,scale=0.0625,input_layout="TND",
                     sparse_mode=3,block_size=128,actual_seq_lengths=list(range(2,25,2))+[25],
                     actual_seq_lengths_kv=m._KV29[:])
        self.result=(t.zeros_like(q),t.empty(0))
        st=m._stream31(t)
        self.info=dict(pre=st,exit=st,consumer=st,writes=[dict(entry=st,exit=st)],
                       metadata=dict(strides=[list(self.kw[k].stride()) for k in m._FIELDS31]),
                       slots_valid=True,cache_bound=True)
        b=dict(slots=[dict(slot=i,query="q"+str(i),score="z") for i in range(13)],
               mask="m",mask_dtype="torch.bool",table_dtype="torch.int32",writes31="hash",
               versions=[m._versions31(self.kw)]*4,heads31=m._heads31(t,self.result[0])[1])
        self.entered=(dict(batch31=b),self.stream,m._binding31(t,self.kw))
        self.post=dict(pre=self.entered[0],stream31=self.info)
        self.reads=0
        self.calls=[]
        self.allocs=0
        self.behavior="sensitive"
        def read(*args):
            self.reads+=1
            x=deepcopy(self.entered[0])
            if self.behavior=="flip" and self.reads==2:
                x["batch31"]["slots"][12]["query"]="changed"
            return (x,)
        m._enter31=read
        def alloc(**kw):
            self.allocs+=1
            self.extra=0 if self.behavior=="no_alloc" else f.OBSERVED
            if self.behavior=="alias":
                return self.result[0]
            return t.empty(64,dtype=t.uint8)
        def out(workspace,out,**kw):
            for name in self.kw:
                self.assertIs(kw[name],self.kw[name])
            self.assertFalse(out[0].any())
            self.assertFalse(out[1].any())
            value=int(workspace[0])
            self.assertTrue((workspace==value).all())
            self.calls.append((value,workspace.data_ptr(),out[0].data_ptr(),out[1].data_ptr()))
            if self.behavior=="sensitive" and value or self.behavior=="unstable" and len(self.calls)==2:
                out[0][22,4,0]=-0.
                out[0][23,5,:3]=2.
            if self.behavior=="stream":
                self.stream.stream_id+=1
            if self.behavior=="bind":
                return (out[0].clone(),out[1])
            if self.behavior=="version":
                self.kw["query"].add_(0.)
            return out
        self.tn=NS(npu_fused_infer_attention_score=NS(out=out),
                   _npu_fused_infer_attention_score_get_max_workspace=alloc)

    def run_probe(self,layer=3):
        x=self.m._fixed_run31(t,self.tn,self.kw,self.result,layer,self.entered,self.info,self.post)
        self.assertFalse(self.result[0].view(t.int16).any())
        self.assertTrue((self.pair==1).all())
        self.post["fixed31"]=x
        return x

    def test_fixed_storage_and_all_pairs(self):
        x=self.run_probe()
        self.assertTrue(x["complete"],x.get("error"))
        self.assertEqual(self.allocs,1)
        self.assertEqual(tuple(c[0] for c in self.calls),f.FILLS)
        self.assertEqual(len(set(c[1:] for c in self.calls)),1)
        self.assertEqual(x["geometry"]["v_minus_k_bytes"],65536)
        self.assertEqual(x["geometry"]["inputs"]["block_table"]["shape"],[15,260])
        self.assertEqual(f.pattern(x["diffs"])[0],"fill_sensitive")
        self.assertEqual(x["diffs"]["A1_B1"]["row22"],1)
        self.assertEqual(x["diffs"]["A1_B1"]["row23"],3)
        self.assertEqual(self.reads,2)
        x["diffs"]["A1_B1"]["total"]=99
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            f.pattern(x["diffs"])

    def test_missing_counter_and_low_budget_fail_closed(self):
        self.behavior="steady"
        x=self.run_probe()
        self.assertTrue(x["complete"],x.get("error"))
        cell=dict(layer=3,logical_kv=self.post)
        with patch.object(f,"OBSERVED",64),patch.object(f.stream,"summarize",return_value={"eligible":True}):
            self.assertTrue(f.summarize(cell,1)["exact"])
            x["versions"][0][3]=None
            self.assertFalse(f.summarize(cell,1)["exact"])
            x["budgets"][0]["free"]=0
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                f.summarize(cell,1)

    def test_unstable(self):
        self.behavior="unstable"
        x=self.run_probe(43)
        self.assertTrue(x["complete"],x.get("error"))
        self.assertEqual(f.pattern(x["diffs"])[0],"within_fill_drift")

    def test_full_batch_post(self):
        self.behavior="flip"
        x=self.run_probe(7)
        self.assertFalse(x["complete"])
        self.assertIn("post input",x["error"])

    def test_budget_and_bypass(self):
        self.assertFalse(self.run_probe(11)["complete"])
        self.assertEqual(self.reads,0)
        self.free=67
        x=self.run_probe()
        self.assertFalse(x["complete"])
        self.assertEqual(x["budgets"][0]["required"],408*f.MIB)
        self.assertEqual(self.allocs,0)
        self.assertEqual(self.calls,[])

    def test_reject_alias(self):
        self.behavior="alias"
        self.m._OBSERVED31=self.result[0].numel()*2
        self.assertIn("overlapping",self.run_probe()["error"])
        self.assertEqual(self.calls,[])

    def test_no_private_allocation(self):
        self.behavior="no_alloc"
        self.assertIn("workspace allocation",self.run_probe()["error"])
        self.assertEqual(self.calls,[])

    def test_input_version(self):
        self.behavior="version"
        self.assertIn("version",self.run_probe()["error"])
        self.assertEqual(len(self.calls),1)

    def test_output_moved(self):
        self.behavior="bind"
        self.assertIn("shadow binding",self.run_probe()["error"])
        self.assertEqual(len(self.calls),1)

    def test_consumer_changed(self):
        self.behavior="stream"
        self.assertFalse(self.run_probe()["complete"])
        self.assertEqual(len(self.calls),1)


if __name__=="__main__":
    unittest.main()
