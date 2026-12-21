"""Synthetic CPU controls for an independent vanilla observer and local context."""
from pathlib import Path
from unittest.mock import patch
import unittest

import test_native25 as history
import test_order24 as fixture
import test_witness26 as tests
import vanilla26 as v


class Vanilla(unittest.TestCase):
    def setUp(self):
        self.a,self.p,self.a3=history.make(1,7),history.make(3,8),history.make(2,7)
        for obj in (self.a,self.p,self.a3):
            obj["events"][v.I][486]=tests.event()
        self.proof=dict(geometry_match=True,processor_verified=True,sampled_all=True)

    def local(self,arm):
        return v.context(self.a,arm,v.n.pair(self.a,arm),self.proof)

    def test_scoped_attribution_only(self):
        native=self.local(self.a3)
        parent=self.local(self.p)
        self.assertTrue(native["strict"] and native["eligible"])
        self.assertTrue(parent["eligible"] and parent["only_487_request"])
        self.assertFalse(parent["strict"] or parent["same_selected"])
        self.assertEqual(v.choice(self.p)["selected"],tests.token(8))
        self.assertEqual(v.choice(self.a)["selected"],tests.token(7))

    def test_context_drift(self):
        for arm in ("layout","prefix","second","draft","coverage"):
            p=history.make(3,8)
            p["events"][v.I][486]=tests.event()
            if arm=="layout":
                p["layout"][826]=-1
            if arm=="prefix":
                p["rows"][v.I]["ids"][485]=6
            if arm=="second":
                p["rows"][3]["ids"][500]=123
            if arm=="draft":
                p["events"][v.I][486]=tests.event()._replace(draft=tests.token(8))
            if arm=="coverage":
                self.proof["sampled_all"]=False
            self.assertFalse(self.local(p)["eligible"],arm)

    @unittest.skipIf(tests.torch is None,"CPU torch unavailable")
    def test_real_top_two_contrast(self):
        test=tests.Observer()
        def obs(choice):
            focus=test.observed(choice)
            return dict(focus=focus,frames=[focus])
        doc=dict(evidence=obs(8),gates=dict(coverage=True,gdn_coverage=True,first_appearance=True),
                 replay_exact=False,diagnostic_context=False)
        out=v.compare(self.a3,self.p,obs(7),doc,self.local(self.a3),self.local(self.p))
        self.assertTrue(out["prefix_comparable"])
        self.assertFalse(doc["replay_exact"] or doc["diagnostic_context"])
        self.assertEqual(out["finding"],"different_unmasked_raw_winners")
        self.a3["rows"][v.I]["ids"][486]=8
        self.a3["layout"][830]=-1
        out=v.compare(self.a3,self.p,obs(8),doc,self.local(self.a3),self.local(self.p))
        self.assertEqual(out["finding"],"same_observed_replacement")
        self.assertFalse(self.local(self.a3)["strict"])
        doc["gates"]["coverage"]=False
        out=v.compare(self.a3,self.p,obs(8),doc,self.local(self.a3),self.local(self.p))
        self.assertFalse(out["prefix_comparable"])


class VanillaSite(unittest.TestCase):
    def test_site_without_parent_plugin(self):
        fixture.Ordered.setUp(self)
        a,_=fixture.Ordered.native(self)
        p=self.ctx
        v.s.configure(p,a,None,"test",self.deploy)
        p.prompt=v.OBS.token_hash(p.prompts[v.I])
        p.rendered["tw_observe.py"]=v.w.sha(v.w.render(p.prompt))
        with patch.object(v.n,"A1",a["summary"]["owner"]):
            ctx=v.vanilla(p,a)
        doc,files=v.expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        self.assertEqual(doc["launcher_sha"],v.digest(v.__file__))
        self.assertEqual(doc["plugin_env"]["VLLM_PLUGINS"],"ascend,q38_observe,q38_wave")
        self.assertEqual(doc["plugin_hashes"]["tw_observe.py"],p.rendered["tw_observe.py"])
        self.assertNotIn("tw_live.py",ctx.rendered)
        self.assertIn("tw_live.py",p.rendered)
        self.assertEqual(doc["plugin_hashes"]["tw_wave.py"],p.binding["window"])
        self.assertTrue(all(v.digest(v.HERE/k)==h for k,h in v.PINS.items()))
        parent=self.root/"q32.mock"
        (parent/"Aobs").mkdir(parents=True)
        def where(c,folder,arm):
            return folder/"Bobs"
        with patch.object(v.review,"evidence",side_effect=where):
            self.assertEqual(v.evidence(ctx,parent,a),parent/"Aobs")
        (parent/"Bobs").mkdir()
        with self.assertRaisesRegex(ValueError,"not native"):
            v.evidence(ctx,parent,a)


if __name__=="__main__":
    unittest.main()
