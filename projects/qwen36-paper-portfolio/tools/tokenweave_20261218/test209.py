import unittest

from review209 import ORDER,WHEEL,combine


def row(k,i):
    n={10:39,12:36}.get(i,128)
    task="HumanEval" if i>=11 else "GSM8K"
    return dict(binding=dict(profile=k,index=i,task=task,count=n,wheel=WHEEL,owner=f"a-{k}-{i}"),
                proof=dict(pids=[1,2,3,4],resident=692 if k==64 else 0,mixed_events=0,direct_calls=0),
                owner=f"tw209-q{k}-{i:03d}b-example",tokens=n*2,exact=n,correct=n-1,
                same_answers_reuse_frozen_verdict=True,formal=False)


class SerialReviewTest(unittest.TestCase):
    def test_denominators(self):
        rows=[row(*a) for a in ORDER]
        self.assertFalse(combine(rows[:-1])["all_serial_pairs"])
        report=combine(rows)
        self.assertTrue(report["all_serial_pairs"])
        self.assertFalse(report["delivery_accepted"])
        for x in report["groups"].values():
            self.assertEqual(x["GSM8K"]["count"],1319)
            self.assertEqual(x["HumanEval"]["count"],164)

    def test_fail_closed(self):
        a,b=row(32,11),row(64,11)
        for bad in ([b],[a,a],[dict(a,exact=127)],[dict(a,proof=dict(a["proof"],mixed_events=1))],
                    [dict(a,binding=dict(a["binding"],wheel="older"))]):
            with self.assertRaises(ValueError):
                combine(bad)


if __name__=="__main__":
    unittest.main()
