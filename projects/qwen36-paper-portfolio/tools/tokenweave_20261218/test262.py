import unittest
from unittest.mock import patch
from copy import deepcopy
from pair262 import index
from placement263 import CPU, placement
from pathlib import Path
from tempfile import TemporaryDirectory
import json


class Bindings(unittest.TestCase):
    def test_digest_order(self):
        names=[f"x{i}" for i in range(90)]
        prompts={name:(i+15435,3) for i,name in enumerate(names)}
        records=[]
        groups=[names[i:i+30] for i in range(0,90,30)]
        for group in groups:
            hashes=[[f"{i:064x}","0"*64] for i in range(30)]
            rows=[[key,3*i+2,3*i+5] for i,key in enumerate(reversed(group))]
            event=dict(width=5120,height=92,hashes=hashes)
            records.append(dict(rank=2,pid=11,spans=rows,counts=[2]+[3]*30,observed={"0.out.tp":event}))
        records.append(dict(rank=2,pid=11))
        bound=index(records,2,groups,prompts)
        self.assertEqual(bound[15435][1]["0.out.tp"][1],f"{29:064x}")
        for key,bad in (("rank",0),("pid",12),("counts",[91]),("observed",{})):
            sample=deepcopy(records)
            sample[1][key]=bad
            with self.assertRaises(ValueError):
                index(sample,2,groups,prompts)
        for value in (["x31",2,5],["x29",2,6],["x29",3,6]):
            sample=deepcopy(records)
            sample[0]["spans"][0]=value
            with self.assertRaises(ValueError):
                index(sample,2,groups,prompts)

    def test_partition_forecast(self):
        from tree262 import signature
        labels=[0,1,2,3,4,0,6,7,3,2,10,6]
        for lo,hi,first in [(2,270,248),(2681,2982,2681)]:
            changed=[row for row in range(lo,hi) if signature(row,2982,labels)!=signature(row,7820,labels)]
            self.assertEqual(changed,list(range(first,hi)))
        self.assertEqual(signature(0,12,[0]*12),[(0,5120)])
        with self.assertRaises(ValueError):
            signature(12,12,labels)

    def test_digest_required(self):
        row={"rank":1,"pid":1,"counts":[7],"spans":[["id",0,7]],
             "observed":{"0.out.tp":{"height":7,"width":5120,"hashes":[["0"*63,"0"*64]]}}}
        with self.assertRaisesRegex(ValueError,"digest"):
            index([row,row],1,[["id"]],{"id":(15435,7)})

    def test_priority_and_affinity_private_only(self):
        for drift in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp)/"native"
                for tid in (100,101):
                    (root/"task"/str(tid)).mkdir(parents=True)
                masks={tid:{CPU,CPU+1} for tid in (99,100,101)}
                nice={tid:0 for tid in masks}
                ident=dict(server={"pid":99},core=100,start_ticks=17)
                def collect():
                    self.assertEqual(nice,{99:0,100:19,101:0})
                    self.assertTrue(all(v=={CPU} for v in masks.values()))
                    if drift:
                        masks[99]={CPU+1}
                    return 42
                with patch("placement263.identify",return_value=(root,ident)), \
                     patch("placement263.info",return_value=(1,17,"core")), \
                     patch("placement263.os.sched_getaffinity",side_effect=masks.get,create=True), \
                     patch("placement263.os.sched_setaffinity",side_effect=masks.__setitem__,create=True), \
                     patch("placement263.os.PRIO_PROCESS",0,create=True), \
                     patch("placement263.os.getpriority",side_effect=lambda _,p:nice[p],create=True), \
                     patch("placement263.os.setpriority",side_effect=lambda _,p,n:nice.__setitem__(p,n),create=True):
                    path=root.parent/"placement.json"
                    if drift:
                        with self.assertRaises(RuntimeError):
                            placement(root,collect)
                        self.assertFalse(path.exists())
                    else:
                        self.assertEqual(placement(root,collect),42)
                        self.assertEqual(json.loads(path.read_bytes())["after"]["api"],99)
