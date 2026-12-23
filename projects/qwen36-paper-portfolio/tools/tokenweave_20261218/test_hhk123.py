"""S123 CPU tests. No server, NPU library import, or device timing."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import hhk123 as h


PINS = ["5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
        "f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9",
        "520f4513ef4fc97e6b88dc07877cca8e29da0d34e44673fe989e3af002d86381"]
ROWS = [("a",32778,2),("b",32790,2),("c",512,3584),("d",0,3584)]
CTX = NS(cudagraph_runtime_mode=NS(name="NONE"),capturing=False)


def case():
    # The fixture has no backing storage for the large Q/K/V descriptors.
    # A small real state and the actual HHK transform are tested separately.
    cu = [0,3584,7168]
    shapes, out = h._spec123(cu)
    names = ("q","k","v","g","beta","initial_state")
    kw = dict(prebuilt_meta=NS(keep_meta=None,cu_seqlens_host=cu),fused_fwd=lambda:None,
              scale=128**(-0.5))
    for i,(name,shape) in enumerate(zip(names,shapes)):
        stride = (7168*shape[2]*128,128,7168*128,1) if i<3 else (1,)*len(shape)
        kw[name] = NS(device=NS(type="npu"),shape=shape,stride=lambda s=stride:s,
                      dtype=t.float32 if i in (3,5) else t.bfloat16)
    kw["initial_state"].clone=lambda:object()
    def result():
        return tuple(NS(shape=s,device=kw["q"].device,dtype=d) for s,d in zip(out,(t.bfloat16,t.float32)))
    return kw,result


@contextmanager
def worker(rank, bad=False):
    kw, result = case()
    log = []
    def native(**args):
        log.append("orig" if args["initial_state"] is kw["initial_state"] else "check")
        return result()
    def candidate(*a,**args):
        log.append("hhk")
        return result()
    dev = NS(fla_gdn_prefill=native)
    gdn = NS(DeviceOperator=dev)
    modules = {"tw_capture":NS(View=lambda obj,**values:NS(**values),physical=lambda r:r+2),
               "vllm_ascend.ops":NS(gdn=gdn),
               "vllm_ascend.attention":NS(attention_v1=NS(_EXTRA_CTX=NS(
                   capturing=False,is_draft_model=False)))}
    fake = NS(npu=NS(current_device=lambda:rank,is_current_stream_capturing=lambda:False),
              distributed=NS(get_rank=lambda:rank,get_world_size=lambda:4),
              float32=t.float32,bfloat16=t.bfloat16,is_tensor=lambda x:True)
    with patch.dict(sys.modules,modules), patch("os.getpid",return_value=1200+rank), \
         patch.object(h,"_bind123",return_value=(None,PINS)), \
         patch.object(h,"_hhk123",side_effect=candidate), \
         patch.object(h,"_compare123",return_value=[0,0,0,int(bad),0,0]):
        try:
            yield fake, gdn, kw, log
        finally:
            assert gdn.DeviceOperator is dev


class TestHHK123(unittest.TestCase):
    def setUp(self):
        h._sessions123.clear()

    def test_graph_decode_and_pure_prefill_do_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            for rows,ctx in ((ROWS,NS(cudagraph_runtime_mode=NS(name="FULL"))),
                             (ROWS,NS(cudagraph_runtime_mode=NS(name="NONE"),capturing=True)),
                             (ROWS[:2],CTX),(ROWS[2:],CTX),([("a",32768,2),("b",0,2048)],CTX)):
                with h._install123(None,Path(d),1,rows,ctx):
                    pass
            self.assertFalse(list(Path(d).iterdir()))

    def test_layout_and_state_not_mutated(self):
        n = 5
        q,k,v = (t.arange(n*c*128,dtype=t.float32).reshape(1,c,n,128).bfloat16().transpose(1,2)
                 for c in (4,4,12))
        g = t.ones((1,n,12))
        beta = g.bfloat16()
        state = t.arange(12*128*128,dtype=t.float32).view(1,12,128,128)
        before = state.clone()
        meta = NS(cu_seqlens_host=[0,n],chunk_indices_chunk64_host=[0])
        def op(a,b,c,gg,bb,**options):
            for x,y in zip((a,b,c),(q,k,v)):
                self.assertTrue(x.is_contiguous())
                self.assertTrue(t.equal(x,y.transpose(1,2)))
            self.assertEqual(options["layout"],"BNSD")
            self.assertFalse(options["state_v_first"])
            self.assertFalse(options["use_qk_l2norm_in_kernel"])
            self.assertEqual(options["chunk_size"],64)
            packed = options["initial_state"]
            self.assertTrue(t.equal(packed,state.transpose(-1,-2)))
            return c.transpose(1,2),packed.add_(1)
        out,last = h._hhk123(t,lambda x:x,q,k,v,g,beta,state,128**(-0.5),meta,op)
        self.assertTrue(t.equal(out,v))
        self.assertTrue(t.equal(last,before+1))
        self.assertTrue(t.equal(state,before))

    def test_signed_zero_nonfinite(self):
        a,b = t.zeros(2,dtype=t.bfloat16),t.zeros(2)
        c,d = a.clone(),b.clone()
        c[0] = -0.0
        d[0],d[1] = -0.0,float("inf")
        self.assertEqual(h._compare123(t,(a,b),(c,d)),[1,0,0,2,0,1])

    def test_exception_restores_adapter_no_retry(self):
        with tempfile.TemporaryDirectory() as d, worker(0,True) as (fake,gdn,kw,log):
            with self.assertRaisesRegex(RuntimeError,"disagreement"):
                with h._install123(fake,Path(d),3,ROWS,CTX):
                    gdn.DeviceOperator.fla_gdn_prefill(**kw)
            self.assertEqual(log,["check","hhk"])
            event=json.loads((Path(d)/"hhk123-r0.jsonl").read_text())
            self.assertFalse(event["completed"])
            self.assertEqual(event["checks"][0]["diff"],[0,1])

    def collect(self, root):
        for rank in range(4):
            with worker(rank) as (fake,gdn,kw,log):
                for step in (1,2,3):
                    kw["prebuilt_meta"].keep_meta = [] if step==2 else None
                    with h._install123(fake,root,step,ROWS,CTX):
                        for _ in range(48):
                            gdn.DeviceOperator.fla_gdn_prefill(**kw)
                self.assertEqual(log,["check"]+["hhk"]*48+["orig"]*48+["hhk"]*48)

    def test_independent_reader_and_missing_probe(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.collect(root)
            a = h.read(root)
            self.assertEqual((a["steps"],a["taken"],a["checked"],a["fallback"]),(3,384,4,192))
            self.assertEqual(a["geometries"],1)
            self.assertFalse(a["formal"])
            log = root/"hhk123-r0.jsonl"
            lines = [json.loads(x) for x in log.read_text().splitlines()]
            lines[0].update(checked=0,checks=[])
            log.write_text("".join(json.dumps(x)+"\n" for x in lines))
            with self.assertRaisesRegex(ValueError,"native check"):
                h.read(root)

    def test_cache_worker_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.collect(root)
            folder = root/"q38_cache41"
            folder.mkdir()
            for rank in range(4):
                raw = (root/("hhk123-r%d.jsonl"%rank)).read_text().splitlines()
                rows = [dict(rank=rank,physical=rank+2,pid=1200+rank,candidate=True)]
                rows.extend(dict(step=i,layout=json.loads(line)["layout"],mode="NONE")
                            for i,line in enumerate(raw,1))
                path = folder/("rank-%d.jsonl"%rank)
                path.write_text("".join(json.dumps(x)+"\n" for x in rows))
            self.assertTrue(all(x["cache_bound"] for x in h.read(root)["ranks"]))
            rows[-1]["mode"]="FULL"
            path.write_text("".join(json.dumps(x)+"\n" for x in rows))
            with self.assertRaisesRegex(ValueError,"cache step"):
                h.read(root)


if __name__=="__main__":
    unittest.main()
