"""Synthetic clocks and private temporary logs for the S126 CPU reader."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import read126 as r
from test_cycle71_read import events


def store(path,value):
    body = (value if isinstance(value,bytes) else json.dumps(value).encode())
    path.write_bytes(body)
    return sha256(body).hexdigest()


def records(rank):
    pid = 4900+rank
    hhks,logs = [],[]
    for i,step in enumerate(r.STEPS):
        order = r.ORDERS[i%4]
        start = 4 if order=="AH" else 10
        layout = sha256(str(step).encode()).hexdigest()
        common = dict(step=step,rank=rank,pid=pid,layout=layout)
        hhks.append(dict(**common,count=48,taken=45,checked=0,checks=[],completed=True,
                         fallback={"control":3},widths=[2]*16+[7168],
                         uses=[dict(first=1,count=start-1),dict(first=start+3,count=46-start)]))
        cycles = []
        for offset,arm in zip(r.OFFSETS,order):
            factor = (1.2 if rank==1 else 1.) if arm=="A" else (1.1 if rank==2 else 1.)
            cycles.append(dict(offset=offset,arm=arm,n=7200,ms=events(factor)))
        logs.append(dict(**common,physical=rank+2,order=order,cycles=cycles))
    return hhks,logs


class Evidence(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = Path(folder.name).resolve()
        self.stage = base/"D"/"stage"
        self.root = base/"tw126-test.Xyzxy123"/"Bobs"
        for folder in (self.stage,self.root):
            folder.mkdir(parents=True)
        self.doc = dict(owner=self.root.parent.name,cycle126=[],hhk123=dict(ranks=[]),
                        chain126={},formal=False)
        for rank in range(4):
            h,c = records(rank)
            self.doc["hhk123"]["ranks"].append(dict(rank=rank,steps=len(h),pid=4900+rank))
            self.doc["cycle126"].append(None)
            self.save(rank,h,c)

    def save(self,rank,h,c):
        def lines(records):
            return b"".join(json.dumps(x).encode()+b"\n" for x in records)
        self.doc["hhk123"]["ranks"][rank]["sha256"] = store(
            self.root/f"hhk123-r{rank}.jsonl",lines(h))
        self.doc["cycle126"][rank] = store(self.root/f"cycle126-r{rank}.jsonl",lines(c))
        self.pin = store(self.stage/"audit.json",self.doc)

    def audit(self):
        return r.review(self.stage,self.pin)

    def test_slowest_per_window_and_order(self):
        doc = self.audit()
        self.assertFalse(doc["formal"] or doc["same_layer_pairs"] or doc["causal"])
        self.assertEqual(len(doc["frames"]),16)
        self.assertEqual(len(doc["blocks"]),4)
        self.assertEqual([x["samples"] for x in doc["by_order"].values()],[8,8])
        for key in ("AH","HA"):
            self.assertEqual(doc["by_order"][key]["fields"]["whole"]["H_faster"],8)
        for index,row in enumerate(doc["frames"]):
            self.assertEqual(row["A"]["slow_physical"],3)
            self.assertEqual(row["H"]["slow_physical"],4)
            self.assertEqual(row["A"]["boundary"],[2,6] if index%4 in (0,3) else [10,14])
            self.assertAlmostEqual(row["A_minus_H_ms"]["whole"],events()["done"]*.1)
            self.assertAlmostEqual(row["A_minus_H_ms"]["fla"],.33)
            self.assertAlmostEqual(row["A_minus_H_ms"]["whole"],
                                   sum(row["A_minus_H_ms"][k] for k in doc["partition"]))
        json.dumps(doc,allow_nan=False)

    def test_vtc_coverage(self):
        h,c = records(1)
        ms = c[0]["cycles"][0]["ms"]
        for side in ("start","end"):
            del ms["3/vtc."+side]
        self.save(1,h,c)
        doc = self.audit()
        self.assertTrue(doc["partial_vtc"])
        self.assertIsNone(doc["frames"][0]["A_minus_H_ms"]["vtc"])
        self.assertEqual(doc["summary"]["fields"]["vtc"]["observed"],15)
        self.assertEqual(doc["summary"]["fields"]["gdn"]["observed"],16)
        self.assertEqual(doc["frames"][0]["A"]["vtc_layers_by_rank"][1],[5,6])
        ms["3/vtc.end"] = 1.
        self.save(1,h,c)
        with self.assertRaisesRegex(RuntimeError,"partial VTC"):
            self.audit()

    def test_digest_and_clock(self):
        with self.assertRaisesRegex(ValueError,"digest"):
            r.review(self.stage,"c"*64)
        h,c = records(0)
        c[0]["cycles"][0]["ms"]["2/wait.1.end"]=0.
        self.save(0,h,c)
        with self.assertRaises(RuntimeError):
            self.audit()
        (self.root/"cycle126-r0.jsonl").write_text("bad")
        with self.assertRaisesRegex(ValueError,"digest"):
            self.audit()

    def test_wrong_activation_or_control(self):
        for change in (lambda h,c:h[0].update(checked=1),
                       lambda h,c:h[0]["uses"][0].update(count=4),
                       lambda h,c:h[0].update(fallback={"layout":3}),
                       lambda h,c:h[0].update(pid=0),
                       lambda h,c:c[0].update(order="HA"),
                       lambda h,c:c[0]["cycles"][0].update(arm="H"),
                       lambda h,c:c[0]["cycles"][1].update(offset=0),
                       lambda h,c:c[0]["cycles"][0].update(n=7218),
                       lambda h,c:c.pop(),
                       lambda h,c:(h[0].update(layout="c"*64),c[0].update(layout="c"*64))):
            h,c = records(2)
            change(h,c)
            self.save(2,h,c)
            with self.assertRaises(ValueError):
                self.audit()


if __name__=="__main__":
    unittest.main()
