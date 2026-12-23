"""Synthetic non-inference checks of cumulative counting and alignment."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import cohort144 as c


def pair(i, task, start, p, q):
    spec=dict(first_ordinal=start,count=len(p),task=task)
    def side(arm, bits):
        rows=[]
        for j,correct in enumerate(bits,start):
            row=dict(ordinal=j,correct=correct,ids="0"*64,length=2,finish="stop")
            if task=="HumanEval":
                row["protected"]="passed" if correct else "timed_out"
            rows.append(row)
        return dict(arm=arm,index=i,spec=spec,task=task,scored=rows,correct=sum(bits),
                    proof=None if arm=="A" else {"resident":692},full=False,owner=arm+str(i))
    a,b=side("A",p),side("B",q)
    return dict(index=i,plan=dict(spec=spec)),(a,b,c.grade.compare(a,b,i,spec))


class Cumulative(unittest.TestCase):
    def setUp(self):
        items=[pair(0,"GSM8K",0,[True,True,False],[True,True,False]),
               pair(1,"GSM8K",3,[False],[False]),
               pair(2,"HumanEval",4,[True,False],[False,True]),
               pair(3,"MMLU",6,[False],[False])]
        self.catalog,self.pairs=map(list,zip(*items))
        self.targets={"GSM8K":4,"HumanEval":2,"MMLU":1}

    def run_audit(self,n=4):
        return c.aggregate(self.catalog,self.pairs[:n],self.targets)

    def test_denominators(self):
        data=self.run_audit(1)
        self.assertEqual((data["paired_cases"],data["remaining"]),(3,4))
        self.assertFalse(data["all_cases_read"] or data["by_task"]["GSM8K"]["complete"])
        data=self.run_audit(2)
        self.assertEqual(data["by_task"]["GSM8K"]["accuracy_pct"],[50,50])
        self.assertNotIn("MMLU",data["by_task"])

    def test_execution_timeout(self):
        data=self.run_audit()
        h=data["by_task"]["HumanEval"]
        self.assertEqual(h["loss_pp"],0)
        self.assertFalse(h["observed_non_regression"])
        self.assertEqual(h["right_to_wrong"],[4])
        self.assertEqual(h["same_ids_grade_changes"],[4,5])
        self.assertEqual(h["execution_timeout"],[[5],[4]])
        self.assertIsNone(data["by_task"]["MMLU"]["relative_loss_pct"])
        self.assertTrue(data["all_cases_read"])
        self.assertFalse(data["lossless"] or data["formal"])

    def test_missing_and_repeated(self):
        for pairs in ([], self.pairs[1:], [self.pairs[0]]*2, self.pairs[::-1]):
            with self.assertRaises(ValueError):
                c.aggregate(self.catalog,pairs,self.targets)
        self.pairs[1][0]["owner"]=self.pairs[0][0]["owner"]
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_reject_modified(self):
        self.pairs[1][2]["correct"]=[1,1]
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_independent_continuity(self):
        self.catalog[1], self.pairs[1]=pair(1,"GSM8K",2,[True],[True])
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_execution_mismatch(self):
        self.pairs[2][0]["scored"][0]["protected"]="failed"
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_missing_cache(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            for name in ("A.json","B.json","compare.json"):
                (root/name).write_bytes(b"{}")
            data=("".join(hashlib.sha256(b"{}").hexdigest()+"  "+name+"\n"
                           for name in ("A.json","B.json","compare.json"))).encode()
            (root/"results.sha256").write_bytes(data)
            with self.assertRaises(ValueError):
                c.verify_files(root)
