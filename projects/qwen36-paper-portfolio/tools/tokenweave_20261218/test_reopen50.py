"""CPU evidence tests for S50. Does not manufacture any model outputs."""
import unittest
import reopen50 as r


def fixture():
    b=dict(blocks=892,per_request=83,tokens=709817,log_overrides=[])
    a=dict(b,log_overrides=[[924,892]])
    return dict(gates={k:True for k in r.old.ORIGINAL | {"capacity_exact"}},
                native_pool=a,candidate_pool=b,binding=dict(blocks50=b),
                native_blocks_override=892,native_pool_changed=True,capacity_match=True,
                alignment=dict(http=dict(warm_exact=2,measured_exact=32),same_layout=True),
                state=dict(committed_exact=True,ordered_exact=True,committed=17408,
                           same_layout=True,bonus_exact=True,comparable_committed=17408,
                           differing_positions={}),
                cache=dict(exact=True,prior_depth_exact=True,differences={}),replay_exact=True)


class Evidence(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(r.verdict(fixture(),0)["measured"],32)

    def test_status_conflict(self):
        with self.assertRaises(ValueError):
            r.verdict(fixture(),2)

    def test_bad_evidence(self):
        for path, value in [(("native_pool","blocks"),893),(("native_pool","log_overrides"),[]),
                            (("cache","prior_depth_exact"),False),(("state","committed"),17407),
                            (("state","bonus_exact"),False),(("gates","unknown"),True)]:
            data=fixture()
            data[path[0]][path[1]]=value
            with self.assertRaises(ValueError):
                r.verdict(data,0)
