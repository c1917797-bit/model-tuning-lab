from types import SimpleNamespace
import unittest
import torch
import heads100 as h


def need(x,msg):
    if not x:
        raise ValueError(msg)


class Guard(unittest.TestCase):
    def setUp(self):
        src=h.parent.LIVE
        fn=src[src.index(b"def _heads97"):src.index(b"def _score69")]
        self.scope={"_need41":need}
        exec(fn+h.LIVE,self.scope)

    def test_select(self):
        ok=self.scope["_eligible100"]
        ctx=SimpleNamespace(cudagraph_runtime_mode=SimpleNamespace(name="NONE"))
        for size in (32768,65536):
            rows=[["x",size,2],["y",size+3,1]]
            self.assertTrue(ok(ctx,rows,[size]*2))
            self.assertFalse(ok(ctx,rows,[size+1]*2))
            self.assertFalse(ok(ctx,rows[::-1],[size]*2))
        ctx.cudagraph_runtime_mode.name="FULL"
        self.assertFalse(ok(ctx,rows,[size]*2))

    def test_no_native_retry_or_row_change(self):
        q=torch.randn(5,6,256,dtype=torch.bfloat16)
        body=dict(query=q,key=q[:,:1],value=q[:,:1],atten_mask=object(),block_table=object(),
                  num_heads=6,num_key_value_heads=1,input_layout="TND",sparse_mode=3,
                  block_size=128,scale=.0625,actual_seq_lengths=[2,4,5],
                  actual_seq_lengths_kv=[32770,32774,32771])
        rows=[["x",32768,2],["y",32772,2],["z",32770,1]]
        layers=[]
        calls=[]
        def op(**kw):
            self.assertTrue(torch.equal(kw["query"],q[:,len(calls):len(calls)+1]))
            self.assertEqual(kw["num_heads"],1)
            for k in set(body)-{"query","num_heads"}:
                self.assertIs(kw[k],body[k])
            calls.append(kw)
            return kw["query"]*2,None
        fn=self.scope["_score69"]
        y,_=fn(torch,op,body,11,rows,layers)
        self.assertTrue(torch.equal(y,q*2))
        self.assertEqual(layers,[11])
        self.assertEqual(len(calls),6)
        with self.assertRaises(ValueError):
            fn(torch,op,dict(body,extra=True),11,rows,layers)
        self.assertEqual(len(calls),6)
        calls.clear()
        def fail(**kw):
            op(**kw)
            raise RuntimeError("device error")
        with self.assertRaises(RuntimeError):
            fn(torch,fail,body,15,rows,layers)
        self.assertEqual(len(calls),1)
        self.assertEqual(layers,[11])


if __name__=="__main__":
    unittest.main()
