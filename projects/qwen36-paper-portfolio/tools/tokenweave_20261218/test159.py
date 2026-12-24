"""Cross-deployment evidence does not substitute for the original A/B pairing."""
import unittest
from copy import deepcopy
import mix159 as m


def fixture():
    rows=[]
    for task,indices in [("GSM8K",range(10)),("HumanEval",range(1319,1325)),("MMLU",range(1483,1499))]:
        for i in indices:
            rows.append(dict(i=i,task=task,body=str(i),ids=[2,3,4],correct=True,missing=False))
    return [dict(ref=dict(owner=str(j)),env="e",seq=deepcopy(rows)) for j in range(4)]


class Mixed(unittest.TestCase):
    def test_scored_separate_and_no_credit(self):
        result=m.compare(*fixture())
        self.assertEqual(sum(r["n"] for r in result["stats"]["background"].values()),26)
        self.assertEqual(sum(r["n"] for r in result["stats"]["scored"].values()),6)
        self.assertFalse(any(result[k] for k in ("full_credit","lossless","causal","formal")))

    def test_shifted_request_or_changed_body(self):
        arms=fixture()
        arms[2]["seq"][2]["body"]="other"
        with self.assertRaises(ValueError):
            m.compare(*arms)
        arms=fixture()
        arms[1]["seq"].reverse()
        with self.assertRaises(ValueError):
            m.compare(*arms)

    def test_same_score_hides_loss(self):
        a,b,x,y=fixture()
        a["seq"][0]["correct"]=False
        b["seq"][1]["correct"]=False
        b["seq"][1]["missing"]=True
        a["seq"][0]["ids"]=[12]
        b["seq"][1]["ids"]=[7]
        s=m.compare(a,b,x,y)["stats"]["scored"]["GSM8K"]
        self.assertEqual(s["correct"][:2],[1,1])
        self.assertEqual(s["right_to_wrong32"],[1])
        self.assertEqual(s["wrong_to_right32"],[0])

    def test_match_only_through_first(self):
        a,b,x,y=fixture()
        b["seq"][0]["ids"]=[8,2,4]
        x["seq"][0]["ids"]=[8,1,1]
        y["seq"][0]["ids"]=[8,2,4]
        r,=m.compare(a,b,x,y)["splits"]
        self.assertEqual(r["ab"],1)
        self.assertEqual(r["patch_vs_other_native"],2)
        self.assertEqual(r["patch_vs_no_hit"],None)
        self.assertFalse(r["alternate_exact"])
        self.assertTrue(r["alternate_through"])

    def test_different_length(self):
        a,b,x,y=fixture()
        b["seq"][0]["ids"]=[2,3]
        r,=m.compare(a,b,x,y)["splits"]
        self.assertEqual(r["ab"],3)
        self.assertFalse(r["alternate_through"])

    def test_geometry_rejects_gaps_and_ambiguous_prompt(self):
        rows=[[0,1,8,0,0],[1,1,9,1,2],[2,1,10,2,4],[3,1,11,3,6]]
        seq=[dict(i=n,prompt=n) for n in range(8,12)]
        self.assertEqual(m.geometry(rows,seq)["first_if_uncached"],8)
        seq[1]["prompt"]=8
        seq[2]["prompt"]=11
        with self.assertRaises(ValueError):
            m.geometry(rows,seq)
        rows[1][0]=5
        with self.assertRaises(ValueError):
            m.geometry(rows,seq)

class LastLine(unittest.TestCase):
    def test_strict_line(self):
        import mmlu159 as report
        for tag in "ABCD":
            for fmt in ["{}", "Answer: {}", "**{}**", "**Final Answer: {}**", "answer: {}."]:
                self.assertEqual(report.strict_line("Other text.\n"+fmt.format(tag)+"\n"),tag)

    def test_no_partial_or_body_search(self):
        import mmlu159 as report
        for txt in ["","a","A or B","(A)","Answer: C because","B\nexplanation","A. Statement",
                    "possible **A**","A B","**D","Final Answer: *A*","answer: A, B"]:
            self.assertIsNone(report.strict_line(txt))

    def test_truncation_and_missing_count_as_zero(self):
        import mmlu159 as report
        answers=[({},[1],x,why) for x,why in [("A","stop"),("D","stop"),("A","length"),("","stop")]]
        self.assertEqual(report.supplemental(answers,[{"gold":"A"}]*4),
                         dict(correct=1,wrong=1,unparsed=2,denominator=4,acceptance=False))
