"""Host-only checks of rank selection, isolation and operator arguments.

Synthetic arithmetic checks wiring only. It never substitutes for the original
four TP input and local-sum digests in the device experiment.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import reconstruct34 as r


def raw(x):
    return x.contiguous().view(t.uint8).numpy().tobytes()


class Inventory(unittest.TestCase):
    def test_scoped_weight_reader_and_tp_axis(self):
        original = dict(r.conv24.SPEC)
        payload = bytearray()
        values = dict(norm=t.arange(4).bfloat16(),out=t.arange(48).reshape(6,8).bfloat16())
        mapping,header,spec = {},{},{}
        for key,x in values.items():
            b = raw(x)
            suffix = r.SPEC[key][0]
            name = r.conv24.PREFIX+suffix
            mapping[name] = "test.safetensors"
            header[name] = dict(data_offsets=[len(payload),len(payload)+len(b)],
                                shape=list(x.shape),dtype="BF16")
            spec[key] = (suffix,tuple(x.shape),"BF16",sha256(b).hexdigest())
            payload.extend(b)
        hdr = json.dumps(header).encode()
        index = json.dumps(dict(weight_map=mapping)).encode()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root/"test.safetensors"
            model.write_bytes(len(hdr).to_bytes(8,"little")+hdr+payload)
            (root/"model.safetensors.index.json").write_bytes(index)
            with patch.object(r.emb,"MODEL",root),patch.object(r,"SPEC",spec), \
                 patch.object(r.conv24,"INDEX",sha256(index).hexdigest()):
                buf = r._output()
                for rank in range(4):
                    norm,shard = r._shard(t,buf,rank)
                    self.assertTrue(t.equal(norm,values["norm"]))
                    self.assertTrue(t.equal(shard,values["out"][:,rank*2:rank*2+2]))
                    self.assertTrue(shard.is_contiguous())
                for rank in (-1,False,4):
                    with self.assertRaises(ValueError):
                        r._shard(t,buf,rank)
                payload[-1] ^= 1
                model.write_bytes(len(hdr).to_bytes(8,"little")+hdr+payload)
                with self.assertRaisesRegex(ValueError,"weight digest"):
                    r._output()
        self.assertEqual(original,r.conv24.SPEC)

    def test_pins_and_cpu_manifest(self):
        self.assertEqual(r._sources(),r.SOURCES)
        with patch.object(r.conv24,"manifest",return_value={}), \
             patch.object(r.emb,"_ranges",return_value={}), \
             patch.object(r,"_output",return_value={}), \
             patch.object(r,"_weight_pins",side_effect=lambda _,rank:{"rank":rank}):
            pins = r.manifest()
            self.assertEqual(json.loads(json.dumps(pins)),pins)
            self.assertEqual([x["rank"] for x in pins["weights"]],list(range(4)))
            pins["index_sha256"] = "stale"
            with self.assertRaisesRegex(ValueError,"stale model plan"):
                r.setup(NS(npu=NS(current_device=lambda:2)),2,pins)

    def test_gate_contract(self):
        x,z,w = (t.zeros(n,dtype=t.bfloat16) for n in ((48,128),(48,128),128))
        def op(*args):
            for i,expected in enumerate((x,w,None,z)):
                self.assertIs(args[i],expected)
            self.assertEqual(args[4:],(1e-6,None,True,True))
            return x
        name = "vllm_ascend.ops.layernorm"
        with patch.dict(sys.modules,{name:NS(LayerNormFn=NS(apply=op))}):
            self.assertIs(r._gate(t,w)(x,z),x)
            with self.assertRaises(ValueError):
                r._gate(t,w.float())


class FirstBlock(unittest.TestCase):
    def setUp(self):
        self.addCleanup(t.set_num_threads,t.get_num_threads())
        t.set_num_threads(1)
        self.n,self.offset,self.total = 4,2,7
        self.ids = [5,7,10,9,8,7]
        self.data = t.arange(4,dtype=t.bfloat16).reshape(4,1).expand(-1,1536)
        self.states = []
        self.native = NS(DeviceOperator=NS(fla_gdn_prefill=self.fla),
                         _get_fla_gdn_prefill_op=lambda:"fused")
        self.model = NS(project=self.project,gemm=self.gemm)
        self.weight = object()
        self.conv = object()
        self.kernel = patch.object(r.conv24,"replay",side_effect=self.replay)
        self.kernel.start()
        self.addCleanup(self.kernel.stop)

    def project(self,ids,*,offset,total):
        self.assertEqual((ids,offset,total),(self.ids[:4],2,7))
        return dict(qkv=t.zeros((4,2560),dtype=t.bfloat16),z=self.data+1,
                    a=t.ones((4,12)),b=t.full((4,12),2.))

    def replay(self,qkv,b,a,state,weight):
        self.assertIsNone(state)
        self.assertIs(weight,self.conv)
        self.assertTrue(qkv.is_contiguous() and bool((b==2).all() and (a==1).all()))
        return {k:k for k in ("q","k","v","g","beta")}

    def meta(self,_,starts,device,*,build_device_metadata):
        self.assertEqual((starts.tolist(),starts.dtype,starts.device.type),([0,4],t.int64,"cpu"))
        self.assertFalse(build_device_metadata)
        return "meta"

    def fla(self,**kw):
        s = kw["initial_state"]
        self.assertEqual((s.shape,s.dtype),((1,12,128,128),t.float32))
        self.assertFalse(s.any())
        self.states.append(s)
        s.fill_(1)
        self.assertEqual((kw["fused_fwd"],kw["scale"],kw["prebuilt_meta"]),
                         ("fused",128**-0.5,"meta"))
        return self.data.reshape(1,4,12,128),s

    def gate(self,x,z):
        self.assertEqual(x.shape,(7*12,128))
        self.assertTrue(t.equal(x[24:72].reshape(4,-1),self.data))
        self.assertFalse(z[:24].any() or z[72:].any())
        return x*2+z

    def gemm(self,x,w,bias):
        self.assertIs(w,self.weight)
        self.assertIsNone(bias)
        self.assertEqual(x.shape,(7,1536))
        self.assertFalse(x[:2].any() or x[6:].any())
        return x[:,:1].expand(7,5120).clone()

    def invoke(self,offset=2,total=7,n=4):
        return r._block(t,self.model,self.conv,self.meta,self.native,self.gate,self.weight,
                        self.ids,offset,total,n)

    def test_two_independent_first_blocks(self):
        x,y = self.invoke()
        x2,y2 = self.invoke()
        self.assertTrue(t.equal(x,self.data*3+1) and t.equal(x2,x))
        self.assertTrue(t.equal(y,x[:,:1].expand(4,5120)) and t.equal(y2,y))
        self.assertTrue(x.is_contiguous() and y.is_contiguous())
        self.assertNotEqual(self.states[0].data_ptr(),self.states[1].data_ptr())

    def test_bad_geometry(self):
        for args in ((2,5,4),(-1,7,4),(2,9,7),(True,7,4),(0,8065,4),(0,7,1)):
            with self.assertRaisesRegex(ValueError,"extent"):
                self.invoke(*args)

    def test_unavailable_kernel(self):
        self.native._get_fla_gdn_prefill_op = lambda:None
        with self.assertRaisesRegex(ValueError,"native FLA"):
            self.invoke()


if __name__=="__main__":
    unittest.main()
