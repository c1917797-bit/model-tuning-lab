"""CPU probes and fail-closed synthetic controls, no NPU or model files."""
from itertools import combinations
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import kprobe25 as k


def fixture():
    x=b"\x80\x3f"*(k.N*len(k.WIDTHS))
    y=x[:12]+b"\0\0"+x[14:]
    base={m:[x]*m for m in k.HEIGHTS}
    special={m:[x]*2688+[y]*(m-2688) for m in k.HEIGHTS}
    return [base,special,base,base]


def scalar():
    return dict(order=dict(observed={name:dict(bits="0x3f80" if i>=2688 else "0xbf80")
                                     for name,(m,i) in k.ANCHORS.items()}),
                sweep={str(m):dict(intervals=[[0,2688,-16512],[2688,m,16256]],
                                   complete=True,count=2,
                                   neighborhood=[-16512]*4+[16256]*5)
                       for m in k.HEIGHTS})


class ProbeTests(unittest.TestCase):
    def test_preregistration(self):
        plan=k.plan()
        self.assertNotIn("report",plan)
        raw=json.dumps(plan).encode()
        reader=SimpleNamespace(read_bytes=lambda:raw)
        self.assertTrue(k.load_plan(reader,plan["pin"])["synthetic_only"])
        del plan["pin"]
        plan["banks"][1][0][0][1][0]=42
        plan["pin"]=k.identity(plan)
        raw=json.dumps(plan).encode()
        with self.assertRaises(ValueError):
            k.load_plan(reader,plan["pin"])

    def test_three_terms(self):
        for i in range(len(k.WIDTHS)):
            cols=[k.columns(r,i) for r in range(k.RANKS)]
            self.assertEqual(len({k.identity(c[:6]) for c in cols}),1)
            self.assertEqual(len({k.identity(c[6:]) for c in cols}),4)
            for col in cols:
                self.assertEqual(len(col),24)
                for points,terms in col:
                    self.assertEqual(len(set(points)),3)
                    self.assertTrue(all(0<=j<5120 for j in points))
                    self.assertEqual(sum(terms),1)
                    self.assertEqual(sorted(abs(x) for x in terms)[0],1)
                    self.assertTrue(all(abs(x) in (1,1<<20,1<<24,1<<26) for x in terms))

    def test_signature_roundtrip(self):
        x=b"\x00\x00"*k.N*len(k.WIDTHS)
        y=b"\x00\x80"+x[2:]
        frames=[x,x,y,y,x]
        r=dict(height=5,replayed=True,**k.compress(frames))
        self.assertEqual(len(r["palette"]),2)
        self.assertEqual(k.expand(r),frames)
        for field,value in (("replayed",False),("raw_sha256","x"),("runs",[[1,5,0]])):
            with self.assertRaises(ValueError):
                k.expand(dict(r,**{field:value}))

    def test_no_truth_in_classes(self):
        workers=fixture()
        labels,d=k.synthetic(workers)
        self.assertEqual(d["classes"],2)
        self.assertEqual(d["common"]["classes"],1)
        self.assertEqual(d["anchors"],dict(A=1,R_at_A_width=0,R=0))
        truth=scalar()
        check=k.evaluate(labels,truth)
        self.assertTrue(check["all_anchor_relations"])
        self.assertTrue(check["pooled"]["exact_relation"])
        self.assertTrue(check["holdout"]["exact_relation"])
        self.assertEqual(check["pooled"]["rows"],sum(k.HEIGHTS))
        # Introducing a real split in an otherwise constant class must fail.
        frame=truth["sweep"]["7168"]
        frame.update(count=3,intervals=[[0,2,16256],[2,2688,-16512],[2688,7168,16256]])
        trial=k.evaluate(labels,truth)
        self.assertGreater(trial["holdout"]["false_merge"],0)
        self.assertGreater(trial["holdout"]["false_split"],0)
        self.assertEqual(k.synthetic(workers)[0],labels)

    def test_common_controls(self):
        workers=fixture()
        x=workers[1][7188][9]
        workers[1][7188][9]=b"\x00\x00"+x[2:]
        with self.assertRaisesRegex(ValueError,"control drift"):
            k.synthetic(workers)

    def test_only_retained(self):
        d=scalar()
        frame=d["sweep"]["7188"]
        frame.update(complete=False,count=129,
                     intervals=[[i,i+1,16256 if i%2 else -16512] for i in range(128)])
        data=k.retained(7188,frame)
        self.assertEqual(len(data),137)
        self.assertNotIn(2683,data)
        self.assertNotIn(2693,data)
        self.assertEqual(data[2687],0xbf80)
        self.assertEqual(data[2689],0x3f80)
        labels,_=k.synthetic(fixture())
        out=k.evaluate(labels,d)
        self.assertFalse(out["all_physical_rows_retained"])
        self.assertEqual(out["pooled"]["rows"],sum(k.HEIGHTS)-7188+137)
        frame["neighborhood"][3]=16256
        with self.assertRaisesRegex(ValueError,"anchor drift"):
            k.evaluate(labels,d)

    def test_pair_counts(self):
        items=[(1,2),(1,3),(2,2),(1,2),(2,1)]
        out=k.metric(items)
        names={(True,True):"same_correct",(False,False):"different_correct",
               (True,False):"false_merge",(False,True):"false_split"}
        for combo,name in names.items():
            n=sum((i==j,x==y)==combo for (i,x),(j,y) in combinations(items,2))
            self.assertEqual(out[name],n)

    def test_cpu_abi(self):
        try:
            import torch as t
        except ImportError:
            self.skipTest("CPU torch unavailable")
        npu=SimpleNamespace(get_npu_format=lambda _:2)
        device=t.device("cpu")
        prior=t.get_num_threads()
        try:
            t.set_num_threads(1)
            banks=[k.weight(t,k.columns(1,i)) for i in range(len(k.WIDTHS))]
            self.assertTrue(all(w.shape==(24,5120) and w.dtype==t.bfloat16 and
                                t.all(w.double().sum(dim=1)==1) for w in banks))
            result=k.segment(t,npu,device,8,banks)
            self.assertEqual(len(k.expand(result)),8)
            with patch.object(npu,"get_npu_format",return_value=29):
                with self.assertRaisesRegex(ValueError,"ND input"):
                    k.segment(t,npu,device,8,banks)
        finally:
            t.set_num_threads(prior)

    def test_pinned_audit(self):
        import manifest24
        import strict24
        from pathlib import Path
        root=k.HERE/"fixture-owner"
        out=root/"results"
        cfg=k.plan()
        files={}
        for rank,frames in enumerate(fixture()):
            head=dict(worker=rank+100,rank=rank,physical=rank+2,pin=cfg["pin"],
                      columns=k.identity(cfg["banks"][rank]),torch="unit",torch_npu="unit",
                      op=cfg["function"],nd=2,synthetic_only=True)
            data=[head]+[dict(height=m,replayed=True,elapsed_s=i+1,
                              **k.compress(frames[m])) for i,m in enumerate(k.HEIGHTS)]
            files[out/f"rank-{rank}.jsonl"]=("\n".join(map(json.dumps,data))+"\n").encode()
        report=dict(owner="other",service=strict24.REFERENCE,formal=False,
                    summary=dict(native=dict(matches_both=176)),pin="4"*64,
                    receipt="5"*64,scalar=scalar())
        raw=json.dumps(report).encode()
        opts=SimpleNamespace(out=out,plan=SimpleNamespace(read_bytes=lambda:json.dumps(cfg).encode()),
                             pin=cfg["pin"],report=SimpleNamespace(read_bytes=lambda:raw),
                             report_sha=k.sha256(raw).hexdigest(),receipt="2"*64)
        original=Path.read_bytes
        with patch.object(Path,"read_bytes",lambda p:files[p] if p in files else original(p)), \
             patch.object(Path,"iterdir",lambda p:iter(files)), \
             patch.object(strict24.q64_audit,"closed"), \
             patch.object(manifest24,"inventory",return_value=set(files)):
            result=k.audit(opts)
            json.dumps(result,sort_keys=True,allow_nan=False)
            self.assertTrue(result["real_comparison"]["pooled"]["exact_relation"])
            self.assertFalse(result["numerical_gate_passed"])
            opts.report_sha="0"*64
            with self.assertRaisesRegex(ValueError,"real receipt SHA"):
                k.audit(opts)
            opts.report_sha=opts.report=None
            pure=k.audit(opts)
            self.assertIsNone(pure["real_comparison"])
            self.assertEqual(pure["partition_sha256"],result["partition_sha256"])
