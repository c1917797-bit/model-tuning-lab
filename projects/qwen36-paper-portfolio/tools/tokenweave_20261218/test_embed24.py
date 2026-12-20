"""Synthetic CPU-only safetensors, TP layout, operator and hash checks."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import embed24 as e

watch=runpy.run_path(str(Path(__file__).with_name("state24_fx.py")),
                     init_globals=dict(register=lambda:None,_sha23=sha256,_need23=e.check))


def digest(t):
    return sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def norm(x,w,eps):
    # Test double only. A server reference is required for NPU byte equality.
    assert eps==1e-6 and w.shape==(e.HIDDEN,)
    return ((x.float()*w.float()).bfloat16(),)


def device_weight(t,w,device,fmt):
    assert device=="cpu" and fmt in (2,29)
    return w


class Embed(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.enable(patch.multiple(e,HIDDEN=4,VOCAB=24,KEY_WIDTH=8,VALUE_WIDTH=12,HEADS=4))
        self.enable(patch.object(e,"_device_weight",side_effect=device_weight))
        self.matrix={}
        mapping={}
        g=torch.Generator().manual_seed(43)
        for label in ("text","embedding"):
            header={}
            body=bytearray()
            for k,shape in e._shapes().items():
                if (k=="embed")!=(label=="embedding"):
                    continue
                key=e.NAMES[k]
                mapping[key]=label+".safetensors"
                w=torch.randn(shape,generator=g).bfloat16()
                self.matrix[k]=w
                raw=w.view(torch.uint8).numpy().tobytes()
                header[key]=dict(dtype="BF16",shape=shape,data_offsets=[len(body),len(body)+len(raw)])
                body.extend(raw)
            hdr=json.dumps(header).encode()
            (self.root/(label+".safetensors")).write_bytes(len(hdr).to_bytes(8,"little")+hdr+body)
        self.index=self.root/"model.safetensors.index.json"
        index=json.dumps(dict(weight_map=mapping)).encode()
        self.index.write_bytes(index)
        self.enable(patch.object(e,"INDEX",sha256(index).hexdigest()))

    def enable(self,ctx):
        ctx.start()
        self.addCleanup(ctx.stop)

    def model(self,rank=0,**kwargs):
        self.calls=[]
        def projection(x,w,bias):
            self.calls.append((x.shape,w.shape,bias))
            return torch.nn.functional.linear(x,w,bias)
        with patch.object(e,"_operators",return_value=(norm,projection,"synthetic")):
            return e.load_rank(rank,"cpu",model=self.root,**kwargs)

    def test_tp4_components_and_embedding(self):
        d=self.matrix
        ids=[21,7,10,5,21,0,23,14]
        pieces=[]
        for rank in range(4):
            model=self.model(rank,qkvz_format=29)
            a=model.embedding(ids)
            self.assertTrue(torch.equal(a,d["embed"][ids]))
            local=model.embedding(ids,local_only=True)
            expected=torch.stack([d["embed"][v] if v//6==rank else torch.zeros_like(a[0]) for v in ids])
            self.assertTrue(torch.equal(local,expected))
            pieces.append(local)
            self.assertFalse(model.embedding([(rank*6+7)%24],local_only=True).any())
            q,k,v=d["qkv"].split([8,8,12])
            qkvz=torch.cat([u.chunk(4)[rank] for u in (q,k,v,d["z"])])
            ba=torch.cat([u.chunk(4)[rank] for u in (d["b"],d["a"])])
            self.assertEqual(model.manifest["weight_sha256"],
                             dict(norm=digest(d["norm"]),qkvz=digest(qkvz),ba=digest(ba)))
            self.assertTrue(torch.equal(model.weights["qkvz"],qkvz))
            self.assertTrue(torch.equal(model.weights["ba"],ba))
            out=model.project(ids)
            ref=norm(d["embed"][ids],d["norm"],e.EPS)[0]
            self.assertTrue(torch.equal(out["norm_in"],ref))
            self.assertTrue(torch.equal(torch.cat((out["qkv"],out["z"]),dim=-1),
                                        torch.nn.functional.linear(ref,qkvz)))
            self.assertTrue(torch.equal(torch.cat((out["b"],out["a"]),dim=-1),
                                        torch.nn.functional.linear(ref,ba)))
        self.assertTrue(torch.equal(sum(pieces),d["embed"][ids]))

    def test_keeps_full_frame_and_original_grid(self):
        seq=[v%24 for v in range(1107)]
        frame=[23,0]+seq+[1]
        m=self.model(2)
        out=m.project(seq,offset=2,frame_ids=frame)
        self.assertEqual(self.calls,[((1110,4),(10,4),None),((1110,4),(2,4),None)])
        expected={k:watch["_snapshot24"](torch,v,True) for k,v in out.items()}
        self.assertEqual(m.snapshots(seq,offset=2,total=1110),expected)
        self.assertEqual(m.snapshots(seq,offset=2,frame_ids=frame,fields=("a",)),
                         dict(a=expected["a"]))
        self.assertTrue(all(len(v["grid"])==18 for v in expected.values()))
        with patch.object(e,"_host_rows",wraps=e._host_rows) as read:
            m.embedding([21,21,3,4,3,11])
            self.assertEqual(read.call_args.args[2],[("embed",3,2),("embed",11,1),("embed",21,1)])

    def test_reject_bad_inputs(self):
        m=self.model()
        for ids in ([],[True],[24],[-1],[1.0],[0]*8065):
            with self.assertRaises(ValueError):
                m.project(ids)
        for kw in (dict(offset=-1),dict(total=0),dict(total=8065),dict(offset=1,total=1),
                   dict(frame_ids=[2]),dict(frame_ids=[1],total=2)):
            with self.assertRaises(ValueError):
                m.project([1],**kw)
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            e.snapshot(torch,torch.tensor([[float("nan")]]))
        with self.assertRaisesRegex(ValueError,"TP rank"):
            self.model(4)
        with self.assertRaisesRegex(ValueError,"weight drift"):
            self.model(0,pins=dict(m.manifest["weight_sha256"],qkvz="bad"))
        with self.assertRaisesRegex(ValueError,"ND or NZ"):
            self.model(0,ba_format=1)

    def test_reject_shard_or_index_drift(self):
        m=self.model()
        shard=self.root/"embedding.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,"shard changed"):
            m.embedding([0])
        with self.assertRaisesRegex(ValueError,"weight ABI"):
            self.model()
        self.index.write_bytes(self.index.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"index drift"):
            self.model()

    def test_operator_selection(self):
        n=NS(ops=NS(_C_ascend=NS(npu_gemma_rms_norm=norm),vllm=NS()),nn=torch.nn)
        self.assertIs(e._operators(n,"auto")[1],torch.nn.functional.linear)
        with self.assertRaisesRegex(ValueError,"not registered"):
            e._operators(n,"native")
        n.ops.vllm.unquantized_gemm=object()
        self.assertIs(e._operators(n,"auto")[1],n.ops.vllm.unquantized_gemm)
        self.assertIs(e._operators(n,"linear")[0],norm)


if __name__=="__main__":
    unittest.main()
