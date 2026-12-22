"""Acceptance gates are isolated from the observed client and original native."""
import copy
import unittest
import measure_gate43 as g


class Check(unittest.TestCase):
    def setUp(self):
        main=dict(emitted=16384,pure_decode=dict(FULL=7,NONE=1),
                  ranks=[dict(prior_mismatch=0,replay_calls=7) for _ in range(4)])
        side=dict(coverage=dict(measured=main),prior_depth_exact=True)
        self.p=dict(coverage_ok=True,paired=True,cache_exact=True,replay_exact=True,B=side,
                    R=copy.deepcopy(side))
        self.b=dict(owner=g.B,coverage=True,free_admission=True,sampler=dict(committed=17408),
                    observed=dict(matched_http_tokens=17408),
                    prior=dict(verified_direct=53952,owner="v",verify_evidence="e"))
        self.r=dict(source=g.B,owner="independent",ordered_api_only=True,
                    sampler=dict(committed=17408),observed=dict(matched_http_tokens=17408),
                    state=dict(ordered_exact=True,committed_exact=True,bonus_exact=True,
                               differing_positions={},committed=17408),
                    cache=dict(exact=True,differences={}),replay_exact=True,
                    gates={k:True for k in g.REQUIRED})
        self.m=dict(mode="measure",caller_env_matches_A=True,plugin_hashes={"x":"y"},
                    verification=dict(plugin_hashes={"x":"y"},owner="v",manifest_sha256="e"))

    def run_gate(self):
        return g.gate(self.p,self.b,self.r,self.m)

    def test_require_all(self):
        self.run_gate()
        for key in g.REQUIRED:
            del self.r["gates"][key]
            with self.assertRaises(ValueError):
                self.run_gate()
            self.r["gates"][key]=False
            with self.assertRaises(ValueError):
                self.run_gate()
            self.r["gates"][key]=True

    def test_false_header_cannot_override_detail(self):
        for obj,key,bad in ((self.r["state"],"bonus_exact",False),
                            (self.r["cache"],"differences",{"conv":1}),
                            (self.p["B"]["coverage"]["measured"],"emitted",16383),
                            (self.p["R"]["coverage"]["measured"]["ranks"][2],"prior_mismatch",1),
                            (self.p["R"]["coverage"]["measured"]["pure_decode"],"FULL",0),
                            (self.m,"caller_env_matches_A",False),
                            (self.m,"plugin_hashes",{"x":"z"}),(self.b,"owner","other")):
            before=obj[key]
            obj[key]=bad
            with self.assertRaises(ValueError):
                self.run_gate()
            obj[key]=before
