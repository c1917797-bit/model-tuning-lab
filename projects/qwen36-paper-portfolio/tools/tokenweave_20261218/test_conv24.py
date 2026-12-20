"""Synthetic TP shards and CPU stand-ins for the native entry contract only."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import conv24


@contextmanager
def model():
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        path=root/"fixture.safetensors"
        data=bytearray()
        header,keys,spec,tensors={},{},{},{}
        for i,(role,(name,shape,dtype,_)) in enumerate(conv24.SPEC.items()):
            key=conv24.PREFIX+name
            keys[key]=path.name
            v=(torch.arange(torch.Size(shape).numel()).reshape(shape)%193+i).bfloat16()
            raw=v.view(torch.int16).numpy().tobytes()
            header[key]=dict(data_offsets=[len(data),len(data)+len(raw)],shape=shape,dtype=dtype)
            data.extend(raw)
            spec[role]=(name,shape,dtype,conv24.digest(raw))
            tensors[role]=v
        h=json.dumps(header).encode()
        path.write_bytes(len(h).to_bytes(8,"little")+h+data)
        index=json.dumps(dict(weight_map=keys)).encode()
        (root/"model.safetensors.index.json").write_bytes(index)
        with patch.multiple(conv24,SPEC=spec,INDEX=conv24.digest(index)):
            yield root,tensors


class Native:
    PAD_SLOT_ID=-1
    @staticmethod
    def _normalize_causal_cache_indices(x):
        return x

    @staticmethod
    def _split_head_first_conv_output(out,nk,nv):
        return tuple(x.transpose(0,1).unsqueeze(0) for x in out.split((nk,nk,nv)))

    def __init__(self,test,w):
        self.test=test
        self.weights=w
        self.DeviceOperator=SimpleNamespace(fused_gdn_gating=self.gating)
        self.calls=[]

    def gating(self,A,a,b,dt):
        self.test.assertIs(A,self.weights.A_log)
        self.test.assertIs(dt,self.weights.dt_bias)
        self.calls.append("gate")
        # Deliberately distinguish a from b, no attempt to emulate CANN.
        return a.float().unsqueeze(0),b.unsqueeze(0)

    def causal_conv1d_fn(self,x,w,bias,*,conv_states,query_start_loc,
                         cache_indices,has_initial_state,activation,pad_slot_id,
                         null_block_id,head_num):
        test=self.test
        test.assertIs(w,self.weights.conv)
        test.assertIsNone(bias)
        test.assertEqual((activation,pad_slot_id,null_block_id,head_num),("silu",-1,0,20))
        test.assertEqual(tuple(conv_states.shape),(2,4,2560))
        test.assertEqual(query_start_loc.tolist(),[0,len(x)])
        test.assertEqual(cache_indices.tolist(),[1])
        test.assertEqual((query_start_loc.dtype,cache_indices.dtype,has_initial_state.dtype),
                         (torch.int32,torch.int32,torch.bool))
        flag=has_initial_state.item()
        self.calls.append("carry" if flag else "new")
        test.assertFalse(conv_states[0].any())
        test.assertFalse(conv_states[1,3].any())
        if not flag:
            test.assertFalse(conv_states[1].any())
        # Stateful fake intentionally overwrites the first three input
        # rows, proving that replay isolates caller memory and the cache.
        previous=conv_states[1,:3].clone()
        conv_states[1,:3].copy_(x[-3:])
        x[:3].copy_(previous)
        return x.view(len(x),20,128).transpose(0,1).contiguous()


class Reconstruct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_tp4_full_tensor_digests_and_rank_cast(self):
        with model() as (root,raw):
            manifest=conv24.manifest(root)
            for rank in range(4):
                w=conv24.load(rank,"cpu",root)
                expected=torch.cat([v.chunk(4)[rank] for v in raw["conv"].split((2048,2048,6144))])
                self.assertEqual(w.rank,rank)
                self.assertEqual(w.conv.shape,(4,2560))
                self.assertTrue(w.conv.is_contiguous())
                self.assertTrue(torch.equal(w.conv,expected[:,0].T))
                self.assertTrue(torch.equal(w.A_log,raw["A_log"].chunk(4)[rank].float()))
                self.assertTrue(torch.equal(w.dt_bias,raw["dt_bias"].chunk(4)[rank]))
                self.assertEqual((w.conv.dtype,w.A_log.dtype,w.dt_bias.dtype),
                                 (torch.bfloat16,torch.float32,torch.bfloat16))
                self.assertEqual(manifest["rank_raw_sha256"][rank]["conv"],
                                 conv24.digest(expected.view(torch.int16).numpy().tobytes()))

    def test_native_binding_records_the_source(self):
        with patch.object(conv24,"_native",return_value=SimpleNamespace(causal_conv1d_fn=model)):
            doc=conv24.native_identity()
        self.assertEqual(doc["causal_sha256"],conv24.digest(Path(__file__).read_bytes()))
        self.assertFalse(doc["causal_pinned"])
        self.assertEqual(doc["pinned"],conv24.SOURCES)

    def test_rank_and_weight_rejection(self):
        with model() as (root,_):
            for rank in (-1,4,True):
                with self.assertRaisesRegex(ValueError,"TP rank"):
                    conv24.load(rank,"cpu",root)
            path=root/"fixture.safetensors"
            with path.open("r+b") as f:
                f.seek(-1,2)
                f.write(b"x")
            with self.assertRaisesRegex(ValueError,"weight digest"):
                conv24.manifest(root)
            (root/"model.safetensors.index.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError,"index digest"):
                conv24.load(0,"cpu",root)

    def test_native_boundaries_and_no_input_writes(self):
        with model() as (root,_):
            w=conv24.load(2,"cpu",root)
        fake=Native(self,w)
        previous=None
        with patch.object(conv24,"_native",return_value=fake):
            for n in (64,65,3):
                qkv=(torch.arange(n*2560).view(n,2560)%127+1).bfloat16()
                b=qkv[:,:12].contiguous()
                a=qkv[:,12:24].contiguous()
                xs=(qkv,b,a,previous)
                kept=[v.clone() for v in xs if v is not None]
                result=conv24.replay(*xs,w)
                for src,dst in zip(xs,kept):
                    self.assertTrue(torch.equal(src,dst))
                q,k,v=[result[name] for name in ("q","k","v")]
                joined=torch.cat([z.flatten(2)[0] for z in (q,k,v)],dim=1)
                expected=qkv.clone()
                expected[:3]=0 if previous is None else previous
                self.assertTrue(torch.equal(joined,expected))
                self.assertTrue(torch.equal(result["g"],a.float().unsqueeze(0)))
                self.assertTrue(torch.equal(result["beta"],b.unsqueeze(0)))
                previous=result["conv_out_state"]
                self.assertTrue(torch.equal(previous,qkv[-3:]))
        self.assertEqual(fake.calls,["new","gate","carry","gate","carry","gate"])

    def test_abi_rejects_before_call(self):
        with model() as (root,_):
            w=conv24.load(0,"cpu",root)
        qkv=torch.zeros((8,2560),dtype=torch.bfloat16)
        a=torch.zeros((8,12),dtype=torch.bfloat16)
        with patch.object(conv24,"_native") as native:
            for x,b,prev in ((qkv.float(),a,None),(qkv,qkv[:,:12],None),
                             (qkv,a,qkv[:4]),(qkv[:2],a[:2],None)):
                with self.assertRaises(ValueError):
                    conv24.replay(x,b,a,prev,w)
            native.assert_not_called()


if __name__=="__main__":
    unittest.main()
