import unittest
from review308 import check_record, totals, WHEEL, CASES
from impact305 import same_head


def fixture(k,i):
    n=90 if i==122 else 384
    target=CASES[k,i]
    return dict(owner=f"service-{k}-{i}",manifest="sealed",profile=k,index=i,formal=False,
                lossless=False,wheel=WHEEL,proof=dict(pids=[1,2,3,4],activated=False,
                subblock_active=True,direct_calls=0),tokens=100,correct=[2,1,2],
                recovered=1,unresolved=0,introduced=0,targets_exact=[target],
                decision=dict(accepted=False,same=n,geometry=True),
                versus_AB=[dict(arm="A",exact=n,different=[],frozen_lost=[],frozen_gain=[],last_lost=[]),
                           dict(arm="B",exact=n-1,different=[target],frozen_lost=[],frozen_gain=[target])])


class TestCohort(unittest.TestCase):
    def test_denominators(self):
        rows=[check_record(fixture(k,i),k,i) for k,i in CASES]
        results=totals(rows)
        self.assertEqual(results["32"]["count"],1626)
        self.assertEqual(results["64"]["count"],768)
        with self.assertRaises(ValueError):
            totals(rows[:-1]+[rows[0]])
        with self.assertRaises(ValueError):
            totals(rows[::-1])

    def test_wheel_and_grade(self):
        for extra in [dict(wheel="rc3"),dict(correct=[2,1,3]),dict(targets_exact=[]),
                      dict(profile=64),dict(introduced=1)]:
            obj=fixture(32,116)
            obj.update(extra)
            with self.assertRaises(ValueError):
                check_record(obj,32,116)

    def test_loss_despite_one_recovery(self):
        obj=fixture(32,116)
        obj.update(introduced=1,correct=[2,1,1])
        obj["versus_AB"][0].update(exact=383,different=[14720],frozen_lost=[14720])
        obj["decision"].update(same=383,geometry=False)
        row=check_record(obj,32,116)
        self.assertTrue(row["target_exact"])
        self.assertEqual(row["lost"],[14720])
        self.assertEqual(row["new"],1)

    def test_shared_head(self):
        self.assertTrue(same_head([[1]*415,[1]*346+[0]*59]))
        self.assertFalse(same_head([[1]*415,[1]*415]))
        self.assertFalse(same_head([[1]*415,[1]*896]))
        self.assertFalse(same_head([[1]*415,[0]*415,[1]*414]))


if __name__=="__main__":
    unittest.main()
