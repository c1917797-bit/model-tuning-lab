"""CPU-only synthetic tests for the S126 post-forward observer and audit."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch as t
import chain109 as c
import read109 as r
import shadow126 as f
from test_fia82 import Clock


def scope():
    env=dict(_sha41=sha256,_need41=f.need)
    exec(c.tap69.LIVE+f.attach(c.LIVE),env)
    return env


def data():
    x=["9"*64]*25
    slots=[dict(slot=j,width=w,first=2*j,n=32811+j,key=j,value=2*j,
                table=j,query=x[2*j:2*j+w],score=x[2*j:2*j+w])
           for j,w in enumerate([2]*12+[1])]
    line=dict(rank=0,pid=30,step=822,layout=r.LAYOUT,kind="chain",plugin="a"*64,ready=False,calls=[])
    for i in (3,11):
        line["calls"].append(dict(layer=i,mask="b"*64,slots=deepcopy(slots),
                                  snap={"query":x,"score":x},replay=[{"score":[]} for i in range(3)]))
    return line


def control(line):
    return dict(rank=line["rank"],physical=line["rank"]+2,layout=line["layout"],step=822,
                candidate=False,mode="NONE",
                calls=[dict(layer=c["layer"],mask=c["mask"],slots=deepcopy(c["slots"])) for c in line["calls"]])


class Shadow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads, old)
        env=scope()
        line=data()
        src=line["calls"][0]["slots"]
        rows=[(s["slot"],s["n"]-s["width"],s["width"]) for s in src]
        q=t.zeros(25,6,256,dtype=t.bfloat16)
        mask=t.ones(2048,2048,dtype=t.bool)
        table=t.arange(266,dtype=t.int32).repeat(13,1)
        kv=t.zeros(266,2,128,256,dtype=t.bfloat16)
        body=dict(query=q,key=kv[:,0],value=kv[:,1],atten_mask=mask,block_table=table,
                  input_layout="TND",num_heads=6,num_key_value_heads=1,scale=0.0625,
                  sparse_mode=3,block_size=128,actual_seq_lengths=list(range(2,25,2))+[25],
                  actual_seq_lengths_kv=[s["n"] for s in src])
        hashes=env["_snap109"](t,q)
        def native(**kw):
            raise AssertionError("unexpected native call in shadow")
        model=SimpleNamespace(blocks={},fia={})
        for item in line["calls"]:
            i=item["layer"]
            item["mask"]=sha256(mask.numpy()).hexdigest()
            item["snap"]=dict(query=hashes,score=hashes)
            for s in item["slots"]:
                a=s["first"]
                s.update(query=hashes[a:a+s["width"]],score=hashes[a:a+s["width"]],
                         table=sha256(table[s["slot"],:(s["n"]+127)//128].numpy()).hexdigest())
            model.blocks[i]=dict(score=q.clone())
            model.fia[i]=(native,body)
        seen=[]
        def v2(**args):
            assert all(args[k] is body[k] for k in env["_FIELDS69"])
            assert args["return_softmax_lse"] is True and args["actual_seq_qlen"] is body["actual_seq_lengths"]
            assert args["actual_seq_kvlen"] is body["actual_seq_lengths_kv"]
            seen.append(1)
            y=q.clone()
            z=t.zeros(25,6,1)
            if len(seen)==2:
                y[22,4,0]=-0.0
                y[23,0,0]=1.0
            if len(seen)==4:
                z[20,0,0]=float("nan")
            return y,z
        tn=SimpleNamespace(npu_fused_infer_attention_score=native,npu_fused_infer_attention_score_v2=v2,
                           __version__="2.10.0.post7")
        module=SimpleNamespace(device_op=SimpleNamespace(torch_npu=tn))
        clock=Clock()
        clock.is_current_stream_capturing=lambda:False
        # The S69 page hasher is tested separately. Supply its per-slot result on tiny fixtures.
        env["_kv69"]=lambda t,x,ids,n,w:(n-32811)*(1 if x is body["key"] else 2)
        with patch.dict(sys.modules,{"vllm_ascend.device":module}),patch.object(t,"npu",clock,create=True):
            for bad_step,bad_rows in ((821,rows),(822,rows[:-1])):
                env["_shadow126"](t,model,bad_step,bad_rows,line)
            assert not seen
            env["_shadow126"](t,model,822,rows,line)
        assert len(seen)==16 and clock.syncs==2
        assert all(env["_snap109"](t,v["score"])==hashes for v in model.blocks.values())
        cls.line=json.loads(json.dumps(line,allow_nan=False))

    def test_attachment_placement(self):
        blob=f.attach(c.LIVE)
        self.assertLess(blob.index(b"line[\"calls\"]=[_detail109"),blob.index(b"_shadow126(t,probe,step"))
        self.assertLess(blob.index(b"_shadow126(t,probe,step"),blob.index(b"path=root/"))
        for bad in (b"",c.LIVE*2,blob):
            with self.assertRaises(ValueError):
                f.attach(bad)

    def test_unchanged_native_and_bit_deltas(self):
        a,b=control(self.line),control(self.line)
        a["calls"][0]["slots"][11]["table"]="a"*64
        b["calls"][1]["slots"][11]["key"]=12
        summary=f.audit(self.line,a,b)
        first,last=summary["layers"]
        self.assertFalse(first["finite"])
        self.assertEqual(first["unique_scores"],2)
        self.assertEqual(first["differences"][1]["live"],dict(rows=[22,23],words=2))
        self.assertEqual(first["differences"][2]["previous"],dict(rows=[22,23],words=2))
        self.assertTrue(first["control"]["a69"]["logical_inputs_equal"])
        self.assertFalse(first["control"]["a69"]["table_equal"])
        self.assertEqual(first["control"]["a72"]["shadow"][1],[22,23])
        self.assertFalse(last["control"]["a72"]["logical_inputs_equal"])
        self.assertTrue(last["finite"] and last["equals_live"])
        self.assertEqual(last["unique_scores"],1)

    def test_bad_receipts(self):
        ref=control(self.line)
        for change in (lambda b:b["trials"].pop(),lambda b:b["args"].update(return_softmax_lse=False),
                       lambda b:b["trials"][1]["first"].__setitem__(22,0),
                       lambda b:b["trials"][0]["lse"].update(shape=[0]),
                       lambda b:b["trials"][0]["lse"].update(dtype="torch.bfloat16"),
                       lambda b:b.update(inputs_unchanged=False)):
            line=deepcopy(self.line)
            change(line["calls"][0]["shadow126"])
            with self.assertRaises(ValueError):
                f.audit(line,ref,ref)
        with self.assertRaises(ValueError):
            f.audit(dict(self.line,step=824),ref,ref)

    def test_read_four_in_memory(self):
        def read_bytes(p):
            rank=int(p.stem[-1])
            return json.dumps(dict(self.line,rank=rank)).encode()
        def ref(p,pin):
            rank=int(p.stem[-1])
            self.assertIn(pin,[v[rank] for v in r.CONTROL.values()])
            return [control(dict(self.line,rank=rank))]
        with patch.object(Path,"read_bytes",read_bytes),patch.object(Path,"is_symlink",return_value=False), \
                patch.object(r,"read",side_effect=ref):
            out=f.read(Path("scope")/"probe"/"Bobs")
        self.assertEqual(out["calls"],64)
        self.assertEqual(len(out["chain109"]),4)
        self.assertFalse(any(out[k] for k in ("repeat_stable","equals_live","finite","formal",
                                               "numerical_gate_passed","model_throughput_credit")))


if __name__=="__main__":
    unittest.main()
