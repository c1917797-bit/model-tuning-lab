"""CPU contract tests for the B-only S130 source. No vLLM or NPU required."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import ragged130 as r


PARENT=b'''
def forward(self,original):
        b=self.input_batch
        count=b.count
        if count<2 or torch.npu.is_current_stream_capturing():
            return original()
        q=self.query_start_loc.np
        n=int(q[count])
        if n<7168 or n>8064 or n%2:
            return original()
        return "mixed B38"
'''


class Tensor:
    def __init__(self,shape,dtype="bf16"):
        self.shape=shape
        self.ndim=len(shape)
        self.dtype=dtype
        self.device=NS(type="npu",index=0)

    def __len__(self):
        return self.shape[0]

    def numel(self):
        from math import prod
        return prod(self.shape)

    def __int__(self):
        raise AssertionError("tensor read")

    def __bool__(self):
        raise AssertionError("tensor truth value")


class View:
    def __init__(self,source,**overrides):
        self.source=source
        vars(self).update(overrides)

    def __getattr__(self,key):
        return getattr(self.source,key)


STACK="""
class Device:
    @staticmethod
    def npu_fused_infer_attention_score(query,key,value,num_heads,num_key_value_heads,scale,**kw):
        return torch_npu.npu_fused_infer_attention_score(query=query,key=key,value=value,
            num_heads=num_heads,num_key_value_heads=num_key_value_heads,scale=scale,**kw)

DeviceOperator=Device
class Impl:
    sinks=sliding_window=kv_sharing_target_layer_name=None
    enable_c8_quant=pcp_enabled=False
    def forward_fused_infer_attention(self,query,key,value,attn_metadata,output,kv_cache=None):
        pair=DeviceOperator.npu_fused_infer_attention_score(**attn_metadata.body)
        assert pair[1] is None
        return pair[0]
"""


def build(receipt=False):
    with patch.object(r,"PARENTS",{sha256(PARENT).hexdigest()}):
        return r.render(PARENT,receipt=receipt)


class Ragged(unittest.TestCase):
    def setUp(self):
        self.capture=False
        self.raise_v2=False
        self.calls=[]
        self.entries=0
        self.ctx=NS(cudagraph_runtime_mode=NS(name="NONE"),capturing=False,attn_metadata={})
        self.t=NS(bfloat16="bf16",float32="fp32",bool="bool",int32="int32",int64="int64",
                  int8="int8",uint8="uint8",is_tensor=lambda x:isinstance(x,Tensor),
                  npu=NS(is_current_stream_capturing=lambda:self.capture),
                  distributed=NS(get_rank=lambda:1))
        def v1(**kw):
            self.calls.append(("v1",kw))
            return "native",None
        def v2(**kw):
            self.calls.append(("v2",kw))
            if self.raise_v2:
                raise RuntimeError("v2 failure")
            q=kw["query"]
            return Tensor(q.shape),Tensor((len(q),6,1),"fp32")
        tn=NS(npu_fused_infer_attention_score=v1,npu_fused_infer_attention_score_v2=v2)
        ns=dict(torch_npu=tn)
        exec(STACK,ns)
        self.dev=ns["Device"]
        self.backend=NS(_EXTRA_CTX=NS(capturing=False,is_draft_model=False),
                        envs_vllm=NS(VLLM_BATCH_INVARIANT=False),DeviceOperator=self.dev,
                        AscendAttentionBackendImpl=ns["Impl"])
        self.original=(self.dev.npu_fused_infer_attention_score,ns["Impl"].forward_fused_infer_attention)
        self.layers=[]
        for i in range(64):
            impl=ns["Impl"]()
            self.layers.append(NS(self_attn=NS(attn=NS(layer_name=str(i),impl=impl))))
        self.runner=NS(model=NS(language_model=NS(model=NS(layers=self.layers))),
                       speculative_config=NS(method="mtp",num_speculative_tokens=1))
        self.modules={"tw_capture":NS(View=View),"torch":self.t,
                      "vllm.forward_context":NS(get_forward_context=lambda:self.ctx),
                      "vllm_ascend.attention":NS(attention_v1=self.backend),
                      "vllm_ascend.device":NS(device_op=NS(BaseDeviceAdaptor=self.dev,torch_npu=tn))}
        m=patch.dict(sys.modules,self.modules)
        m.start()
        self.addCleanup(m.stop)
        self.configure(13,32768)
        self.env=dict(torch=self.t,__file__="tw_live.py")
        exec(build(),self.env)

    def configure(self,count,length):
        ends=list(range(2,2*count,2))+[2*count-1]
        starts=[length+2*i for i in range(count)]
        kv=[p+(2 if i<count-1 else 1) for i,p in enumerate(starts)]
        self.runner.input_batch=NS(count=count,num_computed_tokens_cpu=starts,
                                   num_prompt_tokens=[length]*count)
        self.runner.query_start_loc=NS(np=[0]+ends)
        body=dict(query=Tensor((ends[-1],6,256)),key=Tensor((900,128,256)),
                  value=Tensor((900,128,256)),atten_mask=Tensor((2048,2048),"bool"),
                  block_table=Tensor((count,530),"int32"),actual_seq_lengths=ends,
                  actual_seq_lengths_kv=kv,block_size=128,num_heads=6,num_key_value_heads=1,
                  scale=0.0625,sparse_mode=3,input_layout="TND")
        self.ctx.attn_metadata={str(i):NS(causal=True,num_prefills=0,num_actual_tokens=ends[-1],
                                          body=dict(body)) for i in range(3,64,4)}
        self.body=body

    def original_call(self):
        self.entries+=1
        return [self.layers[i].self_attn.attn.impl.forward_fused_infer_attention(
                None,None,None,self.ctx.attn_metadata[str(i)],None) for i in range(3,64,4)]

    def invoke(self):
        self.calls.clear()
        before=self.entries
        try:
            return self.env["forward"](self.runner,self.original_call)
        finally:
            self.assertEqual(self.entries,before+1)
            self.assertIs(self.backend.DeviceOperator,self.dev)
            self.assertIs(self.dev.npu_fused_infer_attention_score,self.original[0])
            self.assertIs(self.backend.AscendAttentionBackendImpl.forward_fused_infer_attention,
                          self.original[1])
            for layer in self.layers:
                self.assertNotIn("forward_fused_infer_attention",vars(layer.self_attn.attn.impl))

    def test_dynamic_activation_and_identity(self):
        for n,length in ((2,32768),(13,32768),(4,65536),(24,65536)):
            self.configure(n,length)
            self.assertTrue(all(isinstance(x,Tensor) for x in self.invoke()))
            self.assertEqual(len(self.calls),16)
            for api,args in self.calls:
                self.assertEqual(api,"v2")
                for name in ("query","key","value","atten_mask","block_table"):
                    self.assertIs(args[name],self.body[name])
                self.assertIs(args["actual_seq_qlen"],self.body["actual_seq_lengths"])
                self.assertIs(args["actual_seq_kvlen"],self.body["actual_seq_lengths_kv"])
                self.assertTrue(args["return_softmax_lse"])
                self.assertEqual((args["num_query_heads"],args["softmax_scale"]),(6,0.0625))

    def test_capture_is_outside_route_and_mixed_unchanged(self):
        self.env["_ragged130"]=lambda *args:self.fail("unexpected hook")
        self.capture=True
        self.assertEqual(self.invoke(),["native"]*16)
        self.capture=False
        self.runner.query_start_loc.np[-1]=7184
        self.assertEqual(self.env["forward"](self.runner,self.original_call),"mixed B38")
        self.runner.query_start_loc.np[-1]=26
        self.assertEqual(self.invoke(),["native"]*16)

    def test_context_metadata_and_prompt_fallback(self):
        meta=self.ctx.attn_metadata["15"]
        for obj,name,value in ((self.ctx.cudagraph_runtime_mode,"name","FULL"),
                (self.ctx,"capturing",True),(self.backend._EXTRA_CTX,"is_draft_model",True),
                (meta,"num_prefills",1),(meta,"causal",False),
                (self.runner.speculative_config,"num_speculative_tokens",2),
                (self.layers[3].self_attn.attn.impl,"sinks",object())):
            with patch.object(obj,name,value):
                self.assertEqual(self.invoke(),["native"]*16)
        self.runner.input_batch.num_computed_tokens_cpu[3]=9
        self.assertEqual(self.invoke(),["native"]*16)
        self.runner.input_batch.num_computed_tokens_cpu[3]=32774
        self.runner.query_start_loc.np[1]=1
        self.assertEqual(self.invoke(),["native"]*16)

    def test_unsupported_abi_native_once_and_failure_no_retry(self):
        for key,bad in (("actual_seq_lengths",Tensor((13,))),("actual_seq_lengths_kv",[1]*13),
                        ("block_table",None),("sparse_mode",0),("future_option",True)):
            with patch.dict(self.ctx.attn_metadata["3"].body,{key:bad}):
                self.assertEqual(self.invoke()[0],"native")
                self.assertEqual([x for x,_ in self.calls],["v1"]+["v2"]*15)
        self.raise_v2=True
        with self.assertRaisesRegex(RuntimeError,"v2 failure"):
            self.invoke()
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.calls[0][0],"v2")

    def test_optional_atomic_first_and_final(self):
        blob=build(receipt=True)
        exec(blob,self.env)
        emitted={}
        hooks=[]
        class Buffer(StringIO):
            def close(self):
                emitted["pending"]=json.loads(self.getvalue())
                super().close()
        def link(tmp,dst):
            self.assertNotIn(dst.name,emitted)
            self.assertEqual(tmp.parent,dst.parent)
            emitted[dst.name]=emitted.pop("pending")
        with patch.dict("os.environ",{"Q38_WEAVE_DIR":"/scope/logs"}), \
                patch("os.open",return_value=9),patch("os.fdopen",side_effect=lambda *a:Buffer()), \
                patch("os.link",side_effect=link),patch.object(Path,"unlink"), \
                patch.object(Path,"read_bytes",return_value=blob), \
                patch("atexit.register",side_effect=lambda fn,*args:hooks.append((fn,args))):
            self.invoke()
            self.configure(4,65536)
            self.invoke()
            self.assertEqual(len(hooks),1)
            fn,args=hooks[0]
            fn(*args)
        first,last=emitted["ragged130-first-r1.json"],emitted["ragged130-r1.json"]
        self.assertEqual(first["batches"],[[13,25,16]])
        self.assertEqual(last["batches"],[[13,25,16],[4,7,16]])
        self.assertEqual((last["rank"],last["steps"],last["calls"]),(1,2,32))
        self.assertEqual(first["sha256"],sha256(blob).hexdigest())

    def test_default_no_accounting_or_device_reads(self):
        src=build().decode()
        for forbidden in ("_hits130","atexit","os.link","_batches130","req_ids","print(",
                          ".tolist(",".cpu(",".item(","synchronize(",".numpy(",".clone("):
            self.assertNotIn(forbidden,src)
        with self.assertRaises(ValueError):
            r.render(PARENT)
        with patch.object(r,"PARENTS",{sha256(PARENT).hexdigest()}):
            with self.assertRaises(ValueError):
                r.render(PARENT,receipt=1)


if __name__=="__main__":
    unittest.main()
