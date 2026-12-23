import unittest
from unittest.mock import patch
import full151 as f
import queue151 as gate


def side(arm):
    rows=[dict(ordinal=i,length=12,correct=not i,missing=False,finish="stop",ids="f"*64) for i in range(2)]
    return dict(arm=arm,owner=f.tag(0,arm)+".test",index=0,scored=rows,tokens=24,correct=1,
                full=False,spec=dict(task="GSM8K",first_ordinal=0,count=2),
                wheel=None if arm=="A" else f.deploy.WHEEL,
                proof=None if arm=="A" else dict(pids=[1,2,3,4],direct_calls=0))


class Acceptance(unittest.TestCase):
    def test_grade(self):
        a,b=side("A"),side("B")
        v=f.compare(a,b,0,a["spec"])
        self.assertTrue(v["non_regression"])
        self.assertFalse(v["full"] or v["formal"] or v["lossless"] or v["direct_calls"])
        for x in b["scored"]:
            x["correct"]=not x["correct"]
        v=f.compare(a,b,0,a["spec"])
        self.assertEqual(v["right_to_wrong"],[0])
        self.assertFalse(v["non_regression"])

    def test_foreign_or_incomplete(self):
        a=side("A")
        for field,value in (("wheel",None),("owner","tw142-s000b.x"),("index",1),("tokens",23),
                            ("proof",dict(pids=[1]*4)),("scored",[])):
            b=side("B")
            b[field]=value
            with self.assertRaises(ValueError):
                f.compare(a,b,0,a["spec"])

    def test_smoke(self):
        r=dict(wheel=f.deploy.WHEEL,performance=f.deploy.S26,smoke_only=True,all_tasks_preserved=True,
               tasks={k:dict(count=2,right_to_wrong=[]) for k in f.TOTALS})
        f.qualify(r)
        r["tasks"]["HumanEval"]["right_to_wrong"]=[1319]
        with self.assertRaises(ValueError):
            f.qualify(r)

    def test_handoff(self):
        with patch.object(gate.prev,"previous_release",return_value=50),\
             patch.object(gate.q,"alive",return_value=True),\
             patch.object(gate.time,"time",return_value=60),\
             patch.object(gate.sp,"check_output",return_value="") as inspect:
            self.assertIsNone(gate.slot(50,0))
            self.assertIsNone(gate.slot(None,65))
            inspect.assert_not_called()
            self.assertIsNone(gate.slot(None,0))
            inspect.return_value="".join("No running processes found in NPU %d\n"%x for x in range(2,6))
            self.assertEqual(gate.slot(None,0),50)
            gate.prev.previous_release.side_effect=[50,None]
            self.assertIsNone(gate.slot(None,0))
