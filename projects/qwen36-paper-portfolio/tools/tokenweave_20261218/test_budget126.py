"""Synthetic S126 schedule checks. No access to real event traces."""
import json
import unittest

import budget126 as b
import test_read126 as fixture
from test_cycle71_read import events


def exposed(delay=.04):
    e = events()
    for i in range(2,6):
        wait = e[f"{i}/wait.5.start"]
        e[f"{i}/ar2.2.start"] = wait
        e[f"{i}/ar2.2.end"] = wait+delay
    return e


class Budget(unittest.TestCase):
    def test_idle_communication_is_not_exposed(self):
        result = b.rank_path(events())
        self.assertAlmostEqual(result["exposed"],0.)
        for name in b.SCENARIOS[:-1]:
            self.assertAlmostEqual(result["gains"][name],0.)
        self.assertAlmostEqual(result["gains"]["erase_wait_intervals"],1.2)

    def test_launch_gaps_and_jitter(self):
        result = b.rank_path(exposed())
        self.assertAlmostEqual(result["exposed"],.16)
        for fraction in b.LEVELS:
            self.assertAlmostEqual(result["gains"][f"joint_{fraction}"],.16*fraction/100.)
        jitter = b.rank_path(exposed(.051))
        self.assertAlmostEqual(jitter["slop"],.004)
        with self.assertRaises((ValueError,RuntimeError)):
            b.rank_path(exposed(.053))

    def test_switch_and_tie(self):
        e = exposed()
        e["done"] += .055
        quiet = b.rank_path(events())
        rows = [b.rank_path(e),quiet,quiet,quiet]
        result = b.rescore(rows)
        self.assertEqual(result["slow_physical"],2)
        self.assertAlmostEqual(result["cases"]["joint_20"]["saved_ms"],.032)
        self.assertFalse(result["cases"]["joint_20"]["switched"])
        for scenario in ("joint_50","joint_100"):
            changed = result["cases"][scenario]
            self.assertTrue(changed["switched"])
            self.assertEqual(changed["slow_physical"],3)
            self.assertAlmostEqual(changed["saved_ms"],.055)
        with self.assertRaisesRegex(ValueError,"coverage"):
            b.rescore(rows[:-1])
        e["done"] = events()["done"]+.16
        tied = b.rescore([quiet,b.rank_path(e),quiet,quiet])
        self.assertFalse(tied["cases"]["joint_100"]["switched"])

    def test_full_reread_and_redaction(self):
        f = fixture.Evidence()
        f.setUp()
        self.addCleanup(f.doCleanups)
        result = b.review(f.stage,f.pin)
        self.assertEqual(len(result["frames"]),16)
        for order,arms in result["by_order"].items():
            for arm in order:
                self.assertEqual(arms[arm]["samples"],8)
                self.assertAlmostEqual(arms[arm]["cases"]["joint_100"]["mean_saved_ms"],0.)
        self.assertEqual(result["frames"][0]["H"]["boundary"],[10,14])
        self.assertEqual(result["frames"][1]["H"]["boundary"],[2,6])
        self.assertAlmostEqual(result["summary"]["H"]["cases"]["erase_wait_intervals"]["mean_saved_ms"],1.32)
        self.assertFalse(result["formal"] or result["same_layer_pairs"] or result["throughput_claim"])
        serialized = json.dumps(result,allow_nan=False)
        for forbidden in ("2/begin","attention7.start","tw126-test","pid",str(f.root),
                          fixture.records(0)[0][0]["layout"]):
            self.assertNotIn(forbidden,serialized)
        with self.assertRaisesRegex(ValueError,"digest"):
            b.review(f.stage,"0"*64)


if __name__=="__main__":
    unittest.main()
