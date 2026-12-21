"""Synthetic fixtures only, no service/device path."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import geom64_27 as g
import test_q64free27 as fx
import test_q64native27 as replay


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx.Launch.setUpClass()
        cls.addClassCleanup(fx.Launch.doClassCleanups)
        fixture=fx.Launch()
        fixture.setUp()
        cls.addClassCleanup(fixture.doCleanups)
        cls.a,cls.oa,_=fixture.observed("Aobs")
        cls.c,cls.oc,pin=fixture.observed("Bobs")
        cls.fixture=fixture
        cls.pin=pin

    def test_sanitized_free_pair(self):
        opt=NS(control=self.oa,candidate=self.oc,ordered=None,helpers=None,frozen=None,coverage_pin="")
        with patch.object(g.z,"setup",return_value=(self.fixture.ctx,self.fixture.receipts)), \
                patch.dict(g.z.OBS.fc.INPUTS,{65536:("input",self.pin,0)}):
            report=g.audit(opt)
        self.assertEqual(report["free_exact"]["measured_exact"],31)
        self.assertFalse(report["causal_attribution"])
        self.assertIsNone(report["A_C"]["first_output_difference"])
        self.assertNotIn("replay_exact",report)
        self.assertNotRegex(json.dumps(report),r"[a-f0-9]{64}|prompt|\bids\b")
        self.assertEqual(report["A"]["at_27"]["role"],"bonus")
        self.assertIsNone(report["A"]["at_27"]["target_row"])
        self.assertEqual(report["C"]["first"]["physical_row"],
                         self.c[0][2][g.KEY,g.END]["loc"]["row"])

    def test_drift(self):
        for change in (lambda obs:obs[0][1]["records"][g.KEY]["history"].pop(),
                       lambda obs:obs[0][2][g.KEY,g.END]["loc"].update(row=-1),
                       lambda obs:obs[0][2][g.KEY,g.END]["loc"].update(length=9000),
                       lambda obs:obs[1][0].update(flat=-1)):
            data=deepcopy(self.a)
            change(data)
            with self.assertRaises(ValueError):
                g.geometry(data)

    def test_score_layout(self):
        left,right=self.a,deepcopy(self.c)
        hit=right[0][2][g.KEY,g.END]
        hit["inputs"][3]="f"*64
        right[1][0]["margin"]+=0.125
        right[1][26]["choice"]="x"
        right[0][0]["rows"][g.I]["ids"][26]=666
        x,y=g.geometry(left),g.geometry(right)
        y["chunks"][0]["offset"]+=1
        report=g.pair(left,right,x,y)
        self.assertEqual(report["first_different_chunk_placement"],0)
        self.assertEqual(report["first_output_difference"],27)
        self.assertEqual(report["last_anchor"]["input_ranks_changed"],[3])
        self.assertEqual(report["scores"][0]["right_minus_left"]["margin"],0.125)
        self.assertFalse(report["causal_attribution"])

    def test_ordered(self):
        fixture=self.fixture
        mock=replay.Replay()
        mock.root=fixture.root
        mock.ctx=fixture.ctx
        mock.source=self.oc
        with patch.dict(g.z.OBS.fc.INPUTS,{65536:("input",self.pin,0)}):
            ctx,_=g.n.prepare(fixture.ctx,self.oc,fixture.receipts)
            with patch.object(fixture,"ctx",ctx),patch.object(fixture,"stage",mock.stage), \
                 patch.object(g.z,"expected",g.n.expected), \
                 patch.object(g.z,"inspect",side_effect=lambda ctx,owner,*args:g.n.inspect(ctx,owner)):
                _,owner,_=fixture.observed("Aobs")
            with patch.object(g.z,"setup",return_value=(fixture.ctx,fixture.receipts)):
                out=g.audit(NS(control=self.oa,candidate=self.oc,ordered=owner,
                               helpers=None,frozen=None,coverage_pin=""))
        self.assertFalse(out["replay_exact"])
        self.assertFalse(out["R_C"]["causal_attribution"])
        self.assertEqual(out["R"]["first"],out["A"]["first"])
        self.assertNotRegex(json.dumps(out),r"[a-f0-9]{64}|prompt|\bids\b")
