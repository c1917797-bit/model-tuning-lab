"""Synthetic CPU controls. No Ascend hardware or captured data needed."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import torch as t
import qbuffer36 as b


class Clock:
    def __init__(self):
        self.stamps = self.syncs = self.reads = 0

    def current_stream(self):
        return self

    def synchronize(self):
        self.syncs += 1

    def Event(self,enable_timing):
        assert enable_timing
        ev = NS()
        def record():
            assert not self.syncs
            self.stamps += 1
            ev.timestamp = self.stamps
        def elapsed(stop):
            assert self.syncs==1 and stop.timestamp==ev.timestamp+1
            self.reads += 1
            return float(stop.timestamp-ev.timestamp)
        ev.record,ev.elapsed_time = record,elapsed
        return ev


def synthetic():
    # Preserve a nontrivial view and nonzero storage offset.
    query = t.zeros(25,6,260,dtype=t.bfloat16)[:,:,1:257]
    mask = t.zeros(64,65,dtype=t.bool)[:,1:]
    mask[0,2] = True
    return dict(query=query,atten_mask=mask,block_table=t.arange(8,dtype=t.int32),
                key=t.ones(4),value=t.zeros(4))


class Replay(unittest.TestCase):
    def setUp(self):
        self.addCleanup(t.set_num_threads,t.get_num_threads())
        t.set_num_threads(1)

    def test_orders_and_dependencies(self):
        b.verify()
        for block in (0,1):
            order = b.schedule(block)[b.WARM:]
            self.assertEqual(len(order),b.REPS)
            self.assertEqual(len(set(map(tuple,order))),6)
            for name in b.ARMS:
                for pos in range(3):
                    self.assertEqual(sum(v[pos]==name for v in order),b.REPS//3)
                for other in set(b.ARMS)-{name}:
                    self.assertEqual(sum(v.index(name)<v.index(other) for v in order),b.REPS//2)
        self.assertNotEqual(b.schedule(0),b.schedule(1))

    def test_private_views_and_shared_query(self):
        data = synthetic()
        arms = b.build(t,data)
        self.assertIs(arms["q"]["query"],arms["q_mask"]["query"])
        self.assertIs(arms["q"]["atten_mask"],data["atten_mask"])
        for name in ("query","atten_mask"):
            x,y = data[name],arms["q_mask"][name]
            self.assertNotEqual(x.untyped_storage().data_ptr(),y.untyped_storage().data_ptr())
            self.assertEqual((x.shape,x.stride(),x.storage_offset()),(y.shape,y.stride(),y.storage_offset()))
        data["query"] = t.zeros(1,6,256).expand(25,-1,-1)
        with self.assertRaisesRegex(ValueError,"storage|overlapping"):
            b.build(t,data)

    def sweep(self,fail=None):
        data = synthetic()
        clock = Clock()
        order = [k for triple in b.schedule(0) for k in triple]
        sequence = []
        def op(**kw):
            self.assertEqual(clock.syncs,0)
            for k,v in kw.items():
                self.assertTrue(t.equal(v,data[k]))
                if k not in ("query","atten_mask"):
                    self.assertIs(v,data[k])
            actual = ("native" if kw["query"] is data["query"] else
                      "q" if kw["atten_mask"] is data["atten_mask"] else "q_mask")
            sequence.append(actual)
            output = kw["query"].clone()
            if actual==fail and sequence.count(actual)==b.WARM+8:
                output[23,3,200] = -0.0
            return output,None
        with patch.object(t,"npu",clock,create=True):
            result = b.sweep(t,op,data,data["query"].clone(),0)
        self.assertEqual(sequence,order)
        self.assertEqual((clock.syncs,clock.reads,clock.stamps),(1,len(order),2*len(order)))
        self.assertEqual(result["q_writes"],2*(b.REPS+b.WARM))
        self.assertEqual(result["mask_writes"],b.REPS+b.WARM)
        self.assertEqual(result["arms"]["q"]["median_ms_by_launch_position"],[1.]*3)
        return result

    @staticmethod
    def records(example):
        return [dict(block=i,layout=k,kv_rows=2*sum(b.base.LENGTHS),**deepcopy(example))
                for i in range(2) for k in (b.LAYOUTS if i==0 else b.LAYOUTS[::-1])]

    def test_no_drift_cannot_prove_fix(self):
        rows = self.records(self.sweep())
        verdict = b.verdict(rows)
        self.assertTrue(verdict["exact"])
        self.assertFalse(verdict["fix_proven"] or verdict["formal"])
        self.assertEqual(verdict["diagnosis"]["q_mask"],"no_native_instability_observed")
        self.assertEqual(verdict["native_unstable_blocks"],[])
        with self.assertRaisesRegex(ValueError,"coverage"):
            b.verdict(rows[:-1])
        rows[0]["q_writes"] -= 1
        with self.assertRaisesRegex(ValueError,"coverage"):
            b.verdict(rows)

    def test_baseline_transient_and_candidate_failure(self):
        rows = self.records(self.sweep("native"))
        out = b.verdict(rows)
        self.assertFalse(out["exact"] or out["fix_proven"])
        self.assertEqual(len(out["native_unstable_blocks"]),4)
        self.assertTrue(out["all_live_equal_by_arm"]["q"])
        rows = self.records(self.sweep("q_mask"))
        out = b.verdict(rows)
        self.assertFalse(out["exact"] or out["fix_proven"])
        self.assertEqual(out["diagnosis"]["q_mask"],"candidate_mismatch")
        stat = rows[0]["arms"]["q_mask"]
        self.assertEqual((stat["changed_slot11"],stat["different_measured"],stat["unique"]),(1,1,2))
        self.assertEqual(stat["changed_rows"],[0]*23+[1,0])


if __name__=="__main__":
    unittest.main()
