import sys
import unittest
from contextlib import ExitStack
from types import ModuleType,SimpleNamespace as NS
from unittest.mock import patch
import torch
import open28
import q32free27
import stream31 as probe
import tw_capture


class Event:
    def __init__(self,enable_timing):
        assert enable_timing is False
        self.done=False
    def record(self):
        self.done=True
    def query(self):
        return self.done


class Streams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for model in (q32free27,open28):
            site=ModuleType("mock_site")
            body=probe.render(model.render("1"*64))
            assert body.count(b"result=op(*args,**kwargs)")==2
            parent=probe.batch.render(model.render("1"*64))
            for name in (b".wait_event(",b".synchronize("):
                assert body.count(name)==parent.count(name)
            exec(body,site.__dict__)
            assert callable(site.digest) and callable(site._version_kv29)
            assert 'kw["scale"]==0.0625' in parent.decode()
        cls.site=site

    def setUp(self):
        self.stream=NS(stream_id=0)
        self.npu=NS(current_stream=lambda:self.stream,current_device=lambda:1,
                    is_current_stream_capturing=lambda:False,Event=Event)
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(torch,"npu",self.npu,create=True))

    def test_native_writer(self):
        k,v=torch.zeros(2,2,128,256,dtype=torch.bfloat16)
        q=torch.zeros(25,6,256,dtype=torch.bfloat16)
        slots=torch.arange(25,dtype=torch.int64)
        calls=[]
        result=object()
        def native(**kwargs):
            calls.append(kwargs)
            return result
        device=NS(reshape_and_cache=native)
        for name in ("reshape_and_cache","do_kv_cache_update"):
            env=dict(DeviceOperator=device)
            exec("def "+name+"(self,**kw): return DeviceOperator.reshape_and_cache(**kw)",env)
            cls=type("Cache",(),{name:env[name]})
            impl=cls()
            report=dict(errors=[])
            with ExitStack() as stack:
                data=self.site._writer31(stack,torch,cls,{id(impl):3},self.site._thread26(),report,
                                         tw_capture.View)
                out=getattr(impl,name)(key=q[:,0],value=q[:,0],slot_mapping=slots,
                                       key_cache=k,value_cache=v,use_bnsd=False)
                self.assertIs(out,result)
            self.assertIs(getattr(cls,name),env[name])
            self.assertEqual(report["errors"],[])
            kw=dict(key=k,value=v,query=q,block_table=slots,atten_mask=slots,
                    num_heads=6,num_key_value_heads=1,input_layout="TND",scale=0.0625,
                    sparse_mode=3,block_size=128)
            item=self.site._prestream31(torch,data,3,kw)
            heads=self.site._heads31(torch,q)[1]
            b=dict(writes31=self.site.digest(slots.tolist()),heads31=heads)
            self.site._bindstream31(torch,data,3,item,[dict(batch31=b)])
            item["exit"]=self.site._stream31(torch)
            layer=dict(layer=3,logical_kv=dict(pre=dict(batch31=b),stream31=item))
            info=probe.summarize(layer,1)
            self.assertTrue(info["eligible"])
            self.assertTrue(item["ready_before_probe"])
            self.assertTrue(item["ready_at_call"])
            self.stream.stream_id+=1
            item["consumer"]=self.site._stream31(torch)
            self.assertFalse(probe.summarize(layer,1)["eligible"])
            item["writes"].clear()
            self.assertFalse(probe.summarize(layer,1)["complete"])
        self.assertEqual(len(calls),2)

    def test_head_hashes(self):
        q=torch.zeros(25,6,256,dtype=torch.bfloat16)
        rows,heads=self.site._heads31(torch,q)
        self.assertEqual(self.site._pair29(torch,q),rows)
        q[22,4,0]=-0.
        row2,h2=self.site._heads31(torch,q)
        self.assertEqual([j for j in range(25) if row2[j]!=rows[j]],[22])
        self.assertEqual([i for i in range(6) if h2[22][i]!=heads[22][i]],[4])

    def test_bridge(self):
        ctx=NS(cudagraph_runtime_mode="FULL",capturing=False)
        with patch.dict(sys.modules,{"vllm":NS(forward_context=NS(get_forward_context=lambda:ctx))}):
            a=self.site._bridge31(torch,823)
            ctx.cudagraph_runtime_mode="NONE"
            b=self.site._bridge31(torch,824)
        self.assertEqual([e["context"]["mode"] for e in (a,b)],["FULL","NONE"])
        self.assertEqual(a["stream"],b["stream"])
        self.assertTrue(probe.stream_ok(a["stream"],1))
        self.assertFalse(probe.stream_ok(b["stream"],0))


if __name__=="__main__":
    unittest.main()
