"""CPU contract tests for the rendered S69 worker. No service or device."""
from contextlib import ExitStack
from collections import Counter
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import tw_capture
import q32free27
import read69
import row64
import tap69 as tap
from test_row64 import Q32, snapshot


def sha(bits):
    return sha256(bits).hexdigest()


def probe():
    scope = dict(__file__="tw_observe.py")
    exec(compile(tap.render(row64.render(Q32)), "<probe69>", "exec"), scope)
    return NS(**scope)


def raw(x):
    return x.contiguous().view(t.uint8).numpy()


class Producer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads, old)
        cls.c = probe()
        cls.stream = NS(current_device=lambda: 0, current_stream=lambda: 7,
                        is_current_stream_capturing=lambda: False)
        p = patch.object(t, "npu", cls.stream, create=True)
        p.start()
        cls.addClassCleanup(p.stop)
        cls.rows = [[str(i), 33261-2*i, 2] for i in range(12)]+[["tail", 33278, 1]]
        # KV shares storage, has a gap between pages and a non-identity table.
        pages = t.zeros(261, 2, 128, 256, dtype=t.bfloat16)
        pages[:,0,:,0] = t.arange(261)[:,None]
        pages[:,1,:,0] = -t.arange(261)[:,None]
        pages[:,:,:,1] = t.arange(128)
        cls.payload = dict(query=t.arange(25).to(t.bfloat16)[:,None,None].expand(25,6,256),
                           key=pages[:,0], value=pages[:,1], num_key_value_heads=1, num_heads=6,
                           scale=0.0625, atten_mask=t.ones(2048,2048,dtype=t.bool).triu_(1),
                           block_table=t.stack([(t.arange(266,dtype=t.int32)+i) % 261 for i in range(13)]),
                           input_layout="TND", block_size=128, actual_seq_lengths=list(range(2,25,2))+[25],
                           actual_seq_lengths_kv=[p+w for _,p,w in cls.rows], sparse_mode=3)
        cls.payload["block_table"][:,260:] = -1

    def test_hash_binding_and_selection(self):
        base = row64.render(Q32)
        combined = q32free27.render("1"*64)+b"\n"+tap.render(base)
        compile(combined, "<full observer>", "exec")
        for changed in (Q32, base+b"\n", bytearray(base), tap.render(base)):
            with self.assertRaises(ValueError):
                tap.render(changed)
        mode = NS(name="NONE")
        ctx = NS(cudagraph_runtime_mode=mode, capturing=False)
        self.assertTrue(self.c._select69(ctx, self.rows))
        for rows in (self.rows[:-1], list(reversed(self.rows)), self.rows[:-1]+[["x",33279,1]],
                     self.rows[:-1]+[["x",32767,1]], self.rows[:-1]+[["x",33278,2]]):
            self.assertFalse(self.c._select69(ctx, rows))
        with patch.object(mode, "name", "FULL"):
            self.assertFalse(self.c._select69(ctx, self.rows))
        ctx.capturing = True
        self.assertFalse(self.c._select69(ctx, self.rows))

    def test_interleaved_pages_and_invalid_padding(self):
        x = t.zeros(3,2,128,256,dtype=t.bfloat16)
        z = x[:,1]
        z[2,-1,0] = -0.0
        z[0,0,1] = 4
        z[0,1:].fill_(float("nan"))
        ids = t.tensor([2,0])
        entry = self.c._kv69(t,z,ids,129,2)
        self.assertEqual(entry, dict(history=sha(raw(z[2,:127])),target=sha(raw(z[2,-1])),
                                     draft=sha(raw(z[0,0]))))
        z[0,0,1] = float("nan")
        with self.assertRaises(ValueError):
            self.c._kv69(t,z,ids,129,2)
        z[0,0,1] = 3
        self.assertIsNone(self.c._kv69(t,z,ids,129,1)["draft"])

    def test_invalid_operands_or_missing_call_rejected(self):
        recorded = []
        def op(**kw):
            recorded.append(kw)
            return (kw["query"], None)
        for changes in (dict(extra=1), dict(actual_seq_lengths_kv=[0]*13), dict(block_size=256),
                        dict(block_table=t.zeros_like(self.payload["block_table"]))):
            with self.assertRaises(ValueError):
                self.c._score69(t,op,dict(self.payload,**changes),3,self.rows,[])
        with self.assertRaises(ValueError):
            self.c._score69(t,op,self.payload,11,self.rows,[])
        self.assertFalse(recorded)

    def test_real_forward_records_and_original_result(self):
        c = self.c
        env = c._install41.__globals__
        observed = []
        payload = self.payload
        def native(**kw):
            self.assertEqual(kw.keys(),payload.keys())
            self.assertTrue(all(kw[k] is payload[k] for k in kw))
            out = kw["query"].clone()
            out[22,4,0] = -0.0
            observed.append((out,None))
            return observed[-1]

        tn = NS(npu_fused_infer_attention_score=native)
        g = dict(torch_npu=tn,payload=payload,seen=observed)
        exec("""
class DeviceOperator:
    @classmethod
    def npu_fused_infer_attention_score(cls,**kw):
        return torch_npu.npu_fused_infer_attention_score(**kw)
class Impl:
    sinks=sliding_window=kv_sharing_target_layer_name=None
    enable_c8_quant=pcp_enabled=False
    def __init__(self,i):
        self._layer_name="language_model.model.layers.%d.self_attn.attn"%i
    def forward_fused_infer_attention(self,query,key,value,attn_metadata,output,kv_cache=None):
        pair=DeviceOperator.npu_fused_infer_attention_score(**payload)
        assert pair is seen[-1]
        return pair
""",g)
        impl = g["Impl"]
        base = g["DeviceOperator"]
        layers = [NS(self_attn=NS(attn=NS(impl=impl(i)))) for i in range(64)]
        ctx = NS(__file__="ctx", cudagraph_runtime_mode=NS(name="NONE"), capturing=False)
        ctx.get_forward_context = lambda:ctx
        backend = NS(__file__="backend",DeviceOperator=base,AscendAttentionBackendImpl=impl,
                     envs_vllm=NS(VLLM_BATCH_INVARIANT=False),HardwareCapability=NS(CHUNKED_PREFILL_PHASE_SPLIT=0),
                     get_current_hardware_profile=lambda:NS(supports=lambda _:False),
                     _EXTRA_CTX=NS(capturing=False,is_draft_model=False))
        files = {"ctx":"cc1473477dcc7b762c3901b25cc7bf35c06a2c42f193136fed553abf6fe33f0e",
                 "backend":"bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba",
                 "device":"f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9",
                 "tw_observe.py":"1"*64}

        def patched():
            return [i for i,l in enumerate(layers)
                    if "forward_fused_infer_attention" in vars(l.self_attn.attn.impl)]

        class Graph:
            def replay(self):
                return "graph"

        class Runner:
            def _model_forward(self):
                indices=patched()
                if not indices:
                    return Graph().replay() if ctx.cudagraph_runtime_mode.name=="FULL" else "native"
                if self.skip:
                    return "incomplete"
                assert indices==[3,11]
                for i in indices:
                    meta=NS(num_actual_tokens=25,num_prefills=0,causal=True)
                    y=layers[i].self_attn.attn.impl.forward_fused_infer_attention(
                        NS(device=NS(type="npu",index=0)),None,None,meta,None)
                    assert y is observed[-1]
                return y

        class Private(type(Path())):
            def stat(self,*a,**kw):
                result=super().stat(*a,**kw)
                return os.stat_result((result.st_mode & ~0o077,*result[1:]))

        modules = {"vllm":NS(forward_context=ctx), "vllm.forward_context":ctx,
                   "vllm_ascend.attention":NS(attention_v1=backend),
                   "vllm_ascend.device":NS(device_op=NS(__file__="device",torch_npu=tn,BaseDeviceAdaptor=base)),
                   "vllm_ascend.worker.model_runner_v1":NS(NPUModelRunner=Runner),
                   "vllm_ascend.compilation.acl_graph":NS(UpdatableGraph=Graph)}
        runner = Runner()
        runner.skip = False
        runner.model = NS(model=NS(layers=layers))
        runner.vllm_config = NS(speculative_config=NS(method="mtp",num_speculative_tokens=1))
        runner.requests = {j:NS(prompt_token_ids=range(32768)) for j in range(32)}
        env.update(_Path41=Private if os.name=="nt" else Path, digest=lambda prompt: "2"*64,
                   _full41=lambda t,run,ctx,rows,pool,parts,groups:snapshot(c,rows,parts,groups))
        def configure(rows):
            runner.input_batch=NS(req_ids=list(range(len(rows))),num_computed_tokens_cpu=[p for _,p,w in rows],
                                  num_prompt_tokens=[32768]*len(rows))
            runner.query_start_loc=NS(np=c._prefix41([w for _,p,w in rows]))

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            stack.enter_context(patch.dict(sys.modules,modules))
            stack.enter_context(patch.dict(os.environ,Q38_OBSERVE=str(root/"q38_observe"),
                                            Q38_OBSERVE_LENGTH="32768",HCCL_DETERMINISTIC="true"))
            stack.enter_context(patch("importlib.metadata.version",
                                      lambda p:"2.10.0.post7" if p=="torch-npu" else "0.30.0"))
            stack.enter_context(patch.object(tw_capture,"sha",lambda p:files[p]))
            stack.enter_context(patch.object(tw_capture,"physical",lambda i:2+i))
            stack.enter_context(patch.object(t.distributed,"get_rank",return_value=0))
            stack.enter_context(t.inference_mode())
            c._install41()
            first=Runner._model_forward
            c._install41()
            self.assertIs(first,Runner._model_forward)
            try:
                configure([["burst",32768,2]]*32)
                self.assertEqual(runner._model_forward(),"native")
                configure(self.rows)
                ctx.cudagraph_runtime_mode.name="FULL"
                self.assertEqual(runner._model_forward(),"graph")
                self.assertFalse(observed)
                ctx.cudagraph_runtime_mode.name="NONE"
                answer=runner._model_forward()
                self.assertIs(answer,observed[-1])
                self.assertEqual(len(observed),2)
                self.assertFalse(patched())
                runner.skip=True
                with self.assertRaisesRegex(ValueError,"incomplete"):
                    runner._model_forward()
                self.assertFalse(patched())
                runner.skip=False
                with patch.object(tn,"npu_fused_infer_attention_score",side_effect=RuntimeError("boom")) as op:
                    with self.assertRaisesRegex(RuntimeError,"boom"):
                        runner._model_forward()
                    self.assertEqual(op.call_count,1)
                self.assertFalse(patched())
                self.assertIs(backend.DeviceOperator,base)
            finally:
                values = inspect.getclosurevars(first).nonlocals
                for name in ("stream","stream64","stream69"):
                    if values[name] is not None:
                        values[name].close()
                values["pool"].shutdown()
            def docs(name):
                return [json.loads(row) for row in (root/name/"rank-0.jsonl").read_bytes().splitlines()]
            header,*frames = docs("q38_cache41")
            self.assertEqual(len(frames),3)
            self.assertEqual(len(docs("q38_row64")),2)
            doc,=docs("q38_tap69")
            self.assertEqual({k:doc[k] for k in header},dict(header,schema=69))
            self.assertEqual((doc["step"],doc["mode"],doc["replay"],doc["layout"]),
                             (3,"NONE",0,frames[-1]["layout"]))
            self.assertEqual([z["layer"] for z in doc["calls"]],[3,11])
            # Independently derive active S64 rows from the logical positions.
            frame = [[key,p,q,q-1] for key,p,q in self.rows]
            record = NS(parts=[None]*128)
            for name in ("key","value"):
                pieces = []
                for j,(_,p,q) in enumerate(self.rows):
                    for ix in range(p,p+q):
                        page = int(payload["block_table"][j,ix//128])
                        pieces.append(sha256(raw(payload[name][page,ix%128])).digest())
                for layer in (3,11):
                    record.parts[c._ORDER64.index((layer,name[0]))] = b"".join(pieces)
            for i,call in enumerate(doc["calls"]):
                read69.validate_call(call,(3,11)[i],frame,record,Counter())
                self.assertEqual(call["score_calls"],1)
                self.assertEqual(len(call["versions"]),3)
                for j,slot in enumerate(call["slots"]):
                    n=slot["n"]
                    pages=payload["block_table"][j,:(n+127)//128]
                    self.assertEqual(slot["table"],sha(raw(pages)))
                    self.assertEqual(slot["width"],2 if j<12 else 1)
                    for name in ("key","value"):
                        for d in range(slot["width"]):
                            row=n-slot["width"]+d
                            target=payload[name][int(pages[row//128]),row%128]
                            self.assertEqual(slot[name]["draft" if d else "target"],sha(raw(target)))
                    self.assertEqual(slot["score"],[sha(raw(v)) for v in
                        observed[i][0][2*j:2*j+slot["width"]]])


if __name__ == "__main__":
    unittest.main()
