"""Exercise the Q64 dependency calculation on real-format synthetic clocks."""
import unittest
import budget35 as b
import test_cycle32 as fixture


class TestBounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Cycle.setUpClass()
        cls.raw=fixture.Cycle.row["ms"]
        cls.clock=staticmethod(b.z.readers()[1])

    def make(self):
        rows=[[{k:v*(1+int(i==j%4)) for k,v in self.raw.items()} for j in range(8)]
              for i in range(4)]
        stats=[dict(slow_rank=j%4,slow_rank_ms=self.clock(rows[j%4][j])) for j in range(8)]
        return rows,stats

    def test_bounds(self):
        rows,stats=self.make()
        result=b.margins(rows,self.clock,stats)
        self.assertAlmostEqual(result["required_ms"],49376/(269*15))
        for key in ("communication","projection","joint"):
            values=[p[key] for p in result["scenarios_ms"].values()]
            self.assertEqual(values,sorted(values))
        self.assertLessEqual(result["joint_fraction"],result["projection_and_communication_fraction"])

    def test_isolated_step_counts(self):
        rows,stats=self.make()
        result=b.margins(rows,self.clock,stats,steps=68,gap_s=16.765)
        self.assertAlmostEqual(result["required_ms"],16765/(68*15))
        self.assertEqual(result["historical_steps"],68)
        self.assertEqual(b.margins(rows,self.clock,stats)["historical_steps"],269)
        for n,gap in [(0,1),(68,0)]:
            with self.assertRaises(ValueError):
                b.margins(rows,self.clock,stats,steps=n,gap_s=gap)

    def test_rank_mismatch(self):
        rows,stats=self.make()
        stats[4]["slow_rank"]=1
        with self.assertRaises(ValueError):
            b.margins(rows,self.clock,stats)
        with self.assertRaises(ValueError):
            b.margins(rows[:3],self.clock,stats)


if __name__=="__main__":
    unittest.main()
