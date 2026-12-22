"""Synthetic negative checks for single B timing, no model output or permissions."""
from copy import deepcopy
import unittest

import measure_gate53 as g
import test_reopen50


class Gates(unittest.TestCase):
    def setUp(self):
        view = g.v.verdict(test_reopen50.fixture(),0)
        x = dict(emitted=16384,pure_decode=dict(FULL=5,NONE=1),
                 graph_calls_by_rank=[5]*4,prior_mismatch_by_rank=[0]*4)
        arm = dict(graph=dict(measured=x),coverage_ok=True,prior_depth_exact=True,
                   sampler=dict(committed=17408))
        self.view = dict(view,owner=g.OWNER,B=arm,R=deepcopy(arm),ordered_diagnostic_passed=True,
                         ordered_api_only=True,formal=False,free_pair=False,
                         execution=dict(verified_direct_before_launch=53952,direct_calls=9))

    def test_require_23(self):
        g.require_order(self.view)
        for k in list(self.view["gates"]):
            for value in (False,1,None):
                with self.subTest(k=k, value=value), self.assertRaises(ValueError):
                    self.view["gates"][k]=value
                    g.require_order(self.view)
            self.view["gates"][k]=True
        self.view["gates"].pop("capacity_exact")
        with self.assertRaises(ValueError):
            g.require_order(self.view)

    def test_incomplete(self):
        p=self.view
        for obj,key,bad in ((p,"owner","old"),(p,"ordered_diagnostic_passed",False),
                            (p["native_pool"],"blocks",893),(p["state"],"bonus_exact",False),
                            (p["B"]["graph"]["measured"],"graph_calls_by_rank",[5,4,5,5]),
                            (p["R"]["graph"]["measured"],"prior_mismatch_by_rank",[1,0,0,0]),
                            (p["R"]["sampler"],"committed",16384),
                            (p["execution"],"direct_calls",0)):
            saved=obj[key]
            obj[key]=bad
            with self.assertRaises(ValueError):
                g.require_order(p)
            obj[key]=saved

    def test_identity(self):
        plugins={k:"id" for k in g.SITE}
        b=dict(owner=g.old.B,free_admission=True,observer="q",prior=dict(
            verified_direct=53952,verify_evidence="e",owner=g.VERIFY))
        obs=dict(env=dict(Q38_WEAVE_MODE="measure"),plugins=dict(plugins,**{"tw_observe.py":"q"}))
        link=dict(plugin_hashes=plugins,owner=g.VERIFY,manifest_sha256="e")
        plan=dict(mode="measure",caller_env_matches_A=True,plugin_hashes=plugins,verification=link,
                  native=dict(peak_http_inflight=32,measured_apc=0,pressure=dict(preemptions=0)))
        prior=dict(verification=deepcopy(link),audit_exit=2,verification_free_http_exact=False)
        g.identity(b,obs,plan,prior)
        for obj,key,bad in ((prior,"audit_exit",0),(obs,"plugins",plugins),(b,"owner",g.OWNER),
                            (obs,"env",dict(Q38_WEAVE_MODE="measure",Q38_WAVE="v")),
                            (plan,"caller_env_matches_A",False),(plan["native"],"measured_apc",1),
                            (plan["native"],"peak_http_inflight",1),(plan,"mode","verify")):
            saved=obj[key]
            obj[key]=bad
            with self.assertRaises(ValueError):
                g.identity(b,obs,plan,prior)
            obj[key]=saved
