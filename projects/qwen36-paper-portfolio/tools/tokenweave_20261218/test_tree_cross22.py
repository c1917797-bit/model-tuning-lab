"""CPU-only fixtures for tree_cross22.py. No device, service or private data."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tree_cross22 as tc


def fake_inputs():
    rng = np.random.default_rng(20261222)
    return [(rng.integers(-255,256,size=(7722,128),dtype=np.int16).astype(np.float32)
             .view(np.uint32) >> 16).astype(np.uint16) for _ in range(4)]


def fake_reports(inputs,expected,outputs):
    env = {tc.ex.KEY:"true"}
    cfg = dict(env=env)
    cfg["pin"] = tc.ex.identity(cfg)
    reports = []
    observed = tc.evidence(outputs)
    predicted = tc.compare_prediction(outputs,expected)
    for i,x in enumerate(inputs):
        r = dict(rank=i,pid=100+i,physical=i+2,config=cfg,backend="hccl",torch="example",
                 torch_npu=tc.ex.NPU,env=env,inputs={},observed={})
        for src,dst in tc.EDGES:
            r["inputs"][src] = sha256(x).hexdigest()
            r["observed"][dst] = deepcopy(observed)
        reports.append(r)
    reports[0]["predicted"] = {dst:deepcopy(predicted) for _,dst in tc.EDGES}
    return cfg,reports


class Layout(unittest.TestCase):
    def test_exact_factors(self):
        self.assertEqual(tc.CASES,((7314,18),(7314,7184),(7312,18),(7312,7184)))
        self.assertEqual(tc.SOURCE,(48,19,7722))
        self.assertEqual(tc.model.WIDTH,5120)
        self.assertEqual(2*sum(n for n,p in tc.CASES)*tc.model.WIDTH,299540480)
        for n,p in tc.CASES:
            ids = tc.order(n,p)
            self.assertEqual(ids[p],18)
            self.assertEqual(ids[18],p)
            self.assertEqual(int((ids != np.arange(n)).sum()),0 if p == 18 else 2)
            np.testing.assert_array_equal(tc.restore(ids.copy(),p),np.arange(n))
            cuts = tc.model.boundaries(n)
            self.assertLess(19*5120,cuts[1])
            self.assertGreater(7184*5120,cuts[11])
            self.assertEqual(cuts[12],n*5120)
        with self.assertRaises(RuntimeError):
            tc.order(7312,7311)

    def test_binary_counters(self):
        x = np.zeros((300,4),dtype=np.uint16)
        y = x.copy()
        y[1,:2] = [65535,0x8000]
        y[299,3] = 3
        self.assertEqual(tc.counts(x,y),dict(compared_rows=300,compared_words=1200,
                         changed_bits=19,changed_rows=2,changed_words=3))
        with self.assertRaises(RuntimeError):
            tc.counts(x,y.view(np.int16))

    def test_tree_binding(self):
        zones = [dict(zone=i,matches=1,trees=[t]) for i,t in enumerate(tc.model.TREES[:12])]
        report = dict(passed=True,capture_pin=tc.model.PIN,source_sha256=tc.CODE,
                      strict_receipt_sha256=tc.model.VERDICT,holdout=dict(cases=31,rows=227392,different_rows=0),
                      calibration=dict(step=35,layer=2,rows=7200,source="o",mode="identity",
                                       unique_zones=12,zones=zones))
        with TemporaryDirectory() as temp,patch.object(tc,"HERE",Path(temp)):
            path = Path(temp)/"tw22-tree-audit.json"
            path.write_text(json.dumps(report))
            with patch.object(tc,"TRAIN",tc.ex.sha(path)):
                self.assertEqual(tc.frozen(),tc.model.TREES[:12])
                zones[3]["matches"] = 2
                path.write_text(json.dumps(report))
                with self.assertRaisesRegex(RuntimeError,"digest"):
                    tc.frozen()
                with patch.object(tc,"TRAIN",tc.ex.sha(path)):
                    with self.assertRaisesRegex(RuntimeError,"nonunique"):
                        tc.frozen()

    def test_launcher(self):
        sh = (tc.HERE/"tree_cross22.sh").read_text()
        self.assertIn("QWEN_RUN_EVIDENCE:?",sh)
        self.assertIn("set -C",sh)
        self.assertEqual(sh.count("torch.distributed.run"),1)
        self.assertIn("env HCCL_DETERMINISTIC=true ",sh)
        self.assertNotIn("strict",sh)
        self.assertIn("--nproc-per-node=4 --max-restarts=0",sh)
        self.assertIn("--pending --pin",sh)


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = fake_inputs()
        cls.trees = tc.model.TREES[:12]
        with patch.object(tc.model,"WIDTH",128):
            cls.expected = list(tc.predictions(cls.inputs,cls.trees))

    def setUp(self):
        width = patch.object(tc.model,"WIDTH",128)
        width.start()
        self.addCleanup(width.stop)

    def test_all_four_crosses(self):
        actual = tc.evidence(self.expected)
        self.assertTrue(actual["position_sensitive"])
        self.assertTrue(actual["probe_invariant_to_width"])
        self.assertTrue(actual["probe_same_position_bitflips"])
        self.assertTrue(actual["unaffected_rows_intact"])
        pairs = actual["comparisons"]
        self.assertEqual(pairs["position_at_7314"]["common"]["compared_rows"],7314)
        self.assertEqual(pairs["position_at_7312"]["common"]["changed_rows"],2)
        self.assertGreater(pairs["width_at_18"]["other_changed_rows"],0)
        self.assertEqual(pairs["width_at_7184"]["common"]["compared_rows"],7312)
        self.assertEqual(pairs["position_bitflip_interaction"]["common"]["changed_bits"],0)
        self.assertEqual(pairs["native_vs_candidate_layout"]["probe"],pairs["position_at_7314"]["probe"])
        with self.assertRaises(RuntimeError):
            tc.evidence(self.expected[:-1])

    def test_emulated_device_selection(self):
        # The fake collective checks its physical input, then writes a physical
        # result. A logical result fed to the restorer would mask a double swap.
        class Array(np.ndarray):
            device = "cpu"
            def to(self,_):
                return self
            def data_ptr(self):
                return self.ctypes.data
            def is_contiguous(self):
                return self.flags.c_contiguous
        t = SimpleNamespace(from_numpy=lambda x:x.view(Array),bfloat16=np.uint16,
                            index_select=lambda source,axis,ids:source[ids])
        for rank,inp in enumerate(self.inputs):
            calls = []
            def collective(x):
                i = len(calls)
                n,p = tc.CASES[i]
                perm = np.arange(n)
                perm[18],perm[p] = p,18
                np.testing.assert_array_equal(x,inp[perm])
                x[:] = self.expected[i][perm]
                calls.append(i)
            digest = sha256(inp).hexdigest()
            with patch.object(tc.ex,"bf16_bits",lambda t,x,n:x.view(np.int16)):
                outputs = tc.hardware(t,SimpleNamespace(all_reduce=collective),inp,rank)
            self.assertEqual(calls,[0,1,2,3])
            self.assertEqual(sha256(inp).hexdigest(),digest)
            for x,y in zip(outputs,self.expected):
                np.testing.assert_array_equal(x,y)

    def test_detect_mismatching_arms(self):
        copies = [x.copy() for x in self.expected]
        copies[3][18,3] ^= 0x8000
        copies[3][0,0] ^= 3
        cfg,records = fake_reports(self.inputs,self.expected,copies)
        result = tc.assess(cfg,records)
        self.assertFalse(result["passed"])
        self.assertEqual(result["totals"]["changed_rows"],4)
        self.assertEqual(result["totals"]["changed_words"],4)
        self.assertEqual(result["totals"]["changed_bits"],6)
        self.assertEqual(result["failures"][0]["cases"],["n7312_p7184"])
        self.assertFalse(result["observed"]["ar2"]["probe_same_position_bitflips"])
        self.assertFalse(result["observed"]["ar1"]["unaffected_rows_intact"])
        records[2]["observed"]["ar1"]["matrix_sha256"]["n7312_p7184"] = "0"*64
        with self.assertRaisesRegex(RuntimeError,"rank outputs"):
            tc.assess(cfg,records)

    def test_independent_owner_audit(self):
        cfg,records = fake_reports(self.inputs,self.expected,self.expected)
        with TemporaryDirectory() as temp,patch.object(tc.ex.runner.tw_inputs,"private"),\
                patch.object(tc,"plan",return_value=(cfg,{},self.trees)),\
                patch.object(tc.model,"raw",side_effect=lambda root,frame,i,src:self.inputs[i]):
            owner = Path(temp)
            out = owner/"results"
            folder = out/"true"
            folder.mkdir(parents=True)
            (out/"true.rc").write_text("0\n")
            (out/"true.log").write_text("ok\n")
            for i,r in enumerate(records):
                (folder/f"rank-{i}.json").write_text(json.dumps(r))
            pending = tc.audit(owner,out,cfg["pin"])
            self.assertTrue(pending["passed"])
            self.assertEqual(pending["totals"]["compared_rows"],58504)
            self.assertEqual(pending["totals"]["changed_bits"],0)
            self.assertFalse(pending["request_replay"])
            (out/"verdict.json").write_text(json.dumps(pending))
            (owner/"exit_code").write_text("0")
            self.assertEqual(pending,tc.audit(owner,out))
            records[2]["inputs"]["o"] = "0"*64
            (folder/"rank-2.json").write_text(json.dumps(records[2]))
            with self.assertRaisesRegex(RuntimeError,"input drift"):
                tc.audit(owner,out)
            with self.assertRaisesRegex(RuntimeError,"owner pin"):
                tc.audit(owner,out,"0"*64)
            (out/"true.rc").write_text("1")
            self.assertFalse(tc.audit(owner,out)["passed"])


if __name__ == "__main__":
    unittest.main()
