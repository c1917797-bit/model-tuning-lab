"""CPU controls for same-stream output selection, replay and report recheck."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch as t
import fia37 as f


class Clock:
    def __init__(self):
        self.counter=0
        self.done=False

    def current_stream(self):
        return self

    def synchronize(self):
        assert not self.done
        self.done=True

    def Event(self,enable_timing):
        assert enable_timing
        event=SimpleNamespace()
        def record():
            assert not self.done
            self.counter+=1
            event.idx=self.counter
        def elapsed(end):
            assert self.done
            return float(end.idx-event.idx)
        event.record,event.elapsed_time=record,elapsed
        return event


class Guard(unittest.TestCase):
    def setUp(self):
        self.addCleanup(t.set_num_threads,t.get_num_threads())
        t.set_num_threads(1)

    def test_device_selection(self):
        a,b,c=(t.tensor([v,0],dtype=t.bfloat16) for v in (0.,-0.,2.))
        for x,y,z,answer,flags in (
            (a,a,a,a,[1,1,1,1]),(a,b,b,b,[0,0,1,1]),
            (a,b,a,a,[0,1,0,1]),(a,a,b,a,[1,0,0,1]),(a,b,c,b,[0,0,0,0])):
            out,mask=f.select(t,x,y,z)
            self.assertTrue(t.equal(out.view(t.int16),answer.view(t.int16)))
            self.assertEqual(mask.tolist(),flags)

    def test_agreement_must_cover_the_whole_frame(self):
        frames=[t.tensor(v,dtype=t.bfloat16) for v in ([1,0],[0,1],[1,1])]
        _,mask=f.select(t,*frames)
        self.assertFalse(mask.any())

    def test_count_and_schedule(self):
        f.verify()
        self.assertEqual(f.N_BLOCKS*(f.WARM+f.REPS)*4,8448)
        for block in range(f.N_BLOCKS):
            seq=[f.native_first(block,i) for i in range(f.WARM,f.WARM+f.REPS)]
            self.assertEqual(sum(seq),f.REPS//2)
            self.assertEqual(seq[:4],[block%2==0,block%2==1,block%2==1,block%2==0])

    def sample(self,bad):
        clock=Clock()
        q=t.zeros(25,6,256,dtype=t.bfloat16)
        body=dict(query=q,key=q.clone(),metadata=[1,2,3])
        calls=[]
        def op(**kw):
            self.assertFalse(clock.done)
            self.assertTrue(all(kw[k] is x for k,x in body.items()))
            # AB and BA use the exact same arguments. No calls inspect the reference.
            seq=len(calls)
            calls.append(seq)
            output=q.clone()
            if seq in bad:
                output[23,1,123]=bad[seq]
            return output,None
        values=[]
        with patch.object(t,"npu",clock,create=True):
            block=f.block_record(t,op,body,q,0,values)
        self.assertEqual(len(calls),4*(f.WARM+f.REPS))
        self.assertEqual(clock.counter,5*(f.WARM+f.REPS))
        return [block],values,values[0]["sha256"]

    @patch.multiple(f,N_BLOCKS=1,WARM=0,REPS=4)
    def test_raw_failure_retained(self):
        blocks,values,ref=self.sample({1:-0.0})
        r=f.summarize(blocks,values,ref)
        self.assertFalse(r["exact"] or r["formal"] or r["fix_proven"])
        self.assertTrue(r["guard_live_exact"])
        self.assertEqual(r["first_recovered"],1)
        self.assertEqual(r["changed_selection"],[[0,0]])
        self.assertEqual(r["counts"]["first"]["changed_slot11"],1)
        self.assertEqual(r["timing"]["paired_extra_us"],1000.)
        self.assertEqual(r["order_costs"]["guard_first"]["pairs"],2)

    @patch.multiple(f,N_BLOCKS=1,WARM=0,REPS=4)
    def test_second_and_third_repeat_a_wrong_score(self):
        r=f.summarize(*self.sample({2:1,3:1}))
        self.assertEqual(r["first_corrupted"],1)
        self.assertFalse(r["guard_live_exact"] or r["exact"])
        self.assertEqual(r["diagnosis"],"guard_rejected")

    @patch.multiple(f,N_BLOCKS=1,WARM=0,REPS=4)
    def test_all_different_even_when_placeholder_is_reference(self):
        r=f.summarize(*self.sample({1:1,3:2}))
        self.assertEqual(r["counts"]["guard"]["different_calls"],0)
        self.assertEqual(r["rejects"],[[0,0]])
        self.assertFalse(r["guard_live_exact"] or r["exact"])

    @patch.multiple(f,N_BLOCKS=1,WARM=4,REPS=4)
    def test_no_drift_and_warmup(self):
        r=f.summarize(*self.sample({}))
        self.assertTrue(r["exact"])
        self.assertFalse(r["fix_proven"])
        self.assertEqual(r["diagnosis"],"no_first_disagreement_seen")
        r=f.summarize(*self.sample({2:2}))
        self.assertEqual(r["counts"]["second"]["different_measured"],0)
        self.assertEqual(r["counts"]["second"]["different_calls"],1)
        self.assertFalse(r["exact"])

    @patch.multiple(f,N_BLOCKS=1,WARM=0,REPS=4)
    def test_recheck_independent_of_reported_result(self):
        blocks,values,ref=self.sample({1:1})
        r=dict(blocks=blocks,values=values,reference=ref,rank=0,physical=2,
               owner=f.OWNER,manifest=f.CAPTURE[0],source=f.source(),sources=f.PINS,
               layer=3,step=824,columns=f.COLUMNS,warmup=0,measured_per_block=4,
               kv_rows=2*sum(f.base.LENGTHS),summary=f.summarize(blocks,values,ref))
        self.assertEqual(f.audit(r)["first_recovered"],1)
        for key,val in (("physical",5),("manifest",f.CAPTURE[2]),("source",""),("summary",{})):
            with self.assertRaises(ValueError):
                f.audit(dict(r,**{key:val}))
        for index,value in ((5,15),(4,1),(3,-1),(8,0)):
            wrong=deepcopy(r)
            wrong["blocks"][0]["trials"][0][index]=value
            with self.assertRaises(ValueError):
                f.audit(wrong)
        with self.assertRaises(ValueError):
            f.audit(dict(r,blocks=[]))
        values[1]["rows"][23]=0
        with self.assertRaises(ValueError):
            f.audit(r)


if __name__=="__main__":
    unittest.main()
