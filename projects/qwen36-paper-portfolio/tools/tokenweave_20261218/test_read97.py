from types import SimpleNamespace
import unittest
import observe97
import read97


def need(x,msg):
    if not x:
        raise ValueError(msg)


class TestShadow(unittest.TestCase):
    def test_gate(self):
        scope={}
        exec(observe97.LIVE,scope)
        ok=scope["_eligible97"]
        ctx=SimpleNamespace(cudagraph_runtime_mode=SimpleNamespace(name="NONE"))
        rows=[[0,32768,2],[1,32778,1]]
        self.assertTrue(ok(ctx,rows))
        self.assertFalse(ok(ctx,rows[:1]))
        self.assertFalse(ok(ctx,[[0,32767,1]]))
        ctx.cudagraph_runtime_mode.name="FULL"
        self.assertFalse(ok(ctx,rows))

    def test_native_return(self):
        import torch
        from hashlib import sha256
        scope={"_need41":need,"_sha41":sha256}
        code=observe97.LIVE
        exec(observe97.tap69.LIVE[observe97.tap69.LIVE.index(b'def _bits69'):
                                 observe97.tap69.LIVE.index(b'def _rows69')]+code,scope)
        q=torch.arange(3*6*256).to(torch.bfloat16).reshape(3,6,256)
        kw=dict(query=q,input_layout="TND",sparse_mode=3,num_heads=6,num_key_value_heads=1,
                actual_seq_lengths=[2,3],actual_seq_lengths_kv=[32770,32777],
                block_size=128,scale=.0625)
        ops=[]
        def op(**params):
            v=params["query"].clone()
            if params["num_heads"]==1:
                v[1,0,9]=0
            ops.append((v,None))
            return ops[-1]
        records=[]
        result=scope["_score69"](torch,op,kw,11,[[0,32768,2],[1,32776,1]],records)
        self.assertIs(result,ops[0])
        self.assertTrue(torch.equal(q,result[0]))
        self.assertEqual(len(ops),14)
        doc=scope["_check97"](torch,*records[0])
        self.assertEqual(read97.checks(doc,3)["AB"],dict(count=6,first=[1,0,9]))
        self.assertEqual(doc["BB"]["count"],0)
        self.assertEqual(doc["AA"]["count"],0)
        doc["AB"]["count"]=0
        with self.assertRaises(ValueError):
            read97.checks(doc,3)

    def test_spans(self):
        marks=read97.markers()
        spans=[list(a+b)+[2,3] for a,b in zip(marks,marks[1:])]
        line=dict(spans=spans,us=2*len(spans),host_us=3*len(spans))
        data=read97.spans(line)
        self.assertEqual(data["host"]["core"],144)
        self.assertEqual(data["device"]["gdn"],288)
        spans[4][1]="M1"
        with self.assertRaises(ValueError):
            read97.spans(line)

    def test_core_only(self):
        marks=read97.markers(False)
        spans=[list(a+b)+[2,3] for a,b in zip(marks,marks[1:])]
        line=dict(spans=spans,us=2*len(spans),host_us=3*len(spans))
        data=read97.spans(line)
        self.assertEqual(len(spans),129)
        self.assertEqual(data["host"]["core"],144)
        self.assertNotIn("gdn",data["device"])
        self.assertNotIn("gdn",read97.times([[dict(clocks=data)]*4])["host"]["delete"])
        spans[5][4]+=20
        with self.assertRaises(ValueError):
            read97.spans(line)

    def test_switch_rank(self):
        def event(us,core):
            row=dict(forward=us,core=core,gdn=core+1)
            return dict(clocks=dict(device=row,host=row))
        step=[event(120,50),event(110,3),event(100,30),event(95,4)]
        self.assertAlmostEqual(read97.times([step])["device"]["delete"]["core"]["delta_s"],13e-6)


if __name__=="__main__":
    unittest.main()
