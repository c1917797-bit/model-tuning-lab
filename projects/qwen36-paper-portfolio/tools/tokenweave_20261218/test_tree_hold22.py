"""CPU-only tests for TP4 held-out geometries. No private inputs or hardware."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from test_tree22 import bits,independent,ranks
import tree_hold22 as th


def job_fixture():
    predictions = {}
    for _,dst in th.EDGES:
        for n in th.WIDTHS:
            label = f"{dst}_n{n}"
            predictions[label] = {f:sha256((label+(f if n in th.TESTS else "")).encode()).hexdigest()
                                  for f in th.FORMULAS}
    job = dict(protocol=th.protocol(),frame=dict(step=48,layer=19,rows=7722,metadata=["a"]*4),
               inputs={src:[f"{src}{r}" for r in range(4)] for src,_ in th.EDGES},
               env={th.ex.KEY:"true","ASCEND_RT_VISIBLE_DEVICES":"0,1,2,3"},predictions=predictions)
    job["pin"] = th.ex.identity(job)
    return job


def records(job,formula):
    return [dict(rank=r,pid=100+r,physical=r+2,backend="hccl",torch="example",
                 torch_npu=th.ex.NPU,pin=job["pin"],env=job["env"],
                 inputs={src:job["inputs"][src][r] for src,_ in th.EDGES},
                 observed={label:pred[formula] for label,pred in job["predictions"].items()})
            for r in range(4)]


class HeldOut(unittest.TestCase):
    def test_predeclared_cuts(self):
        self.assertEqual(th.WIDTHS,(7306,7318,7310,7311))
        self.assertEqual(th.TESTS,(7306,7318))
        self.assertEqual(th.CONTROLS,(7310,7311))
        self.assertEqual(th.model.WIDTH,5120)
        self.assertEqual(len(set(th.CASES)),8)
        for n in th.WIDTHS:
            old,a,b = (th.boundaries(n,f) for f in th.FORMULAS)
            self.assertEqual(old,th.model.boundaries(n))
            for k,edges in ((128,a),(64,b)):
                self.assertEqual(edges[-1],n*5120)
                for q in range(4):
                    start,c1,c2,end = edges[3*q:3*q+4]
                    self.assertEqual(start,q*1280*n)
                    self.assertEqual(end-start,1280*n)
                    self.assertEqual(c1-start,c2-c1)
                    self.assertEqual((c1-start)%k,0)
                    self.assertLessEqual(end-c2,c1-start)
                    self.assertGreater(end-c2,c1-start-3*k)
            if n in th.TESTS:
                self.assertEqual(tuple(x-y for x,y in zip(a,old)),(0,0,128)*4+(0,))
                self.assertEqual(tuple(x-y for x,y in zip(b,old)),(0,-64,0)*4+(0,))
            else:
                self.assertEqual(old,a)
                self.assertEqual(old,b)
        with self.assertRaises(RuntimeError):
            th.boundaries(7306,"extra")

    def test_fast_predictions_match_independent_full_evaluation(self):
        # Small synthetic widths with the same modulo-three cut patterns.
        # Evaluate every interval independently in float64 using test_tree22.
        arrays = ranks(110,512)
        data = [bits(x) for x in arrays]
        trees = th.model.TREES[:12]
        with patch.object(th.model,"WIDTH",512):
            for n in (100,103,104,105):
                predictions = th.matrix_hashes(data,trees,n)
                self.assertEqual(len(set(predictions.values())),3 if n%3 == 1 else 1)
                for f in th.FORMULAS:
                    edges = th.boundaries(n,f)
                    digest = sha256()
                    for t,lo,hi in zip(trees,edges,edges[1:]):
                        slab = [x.reshape(-1)[lo:hi] for x in arrays]
                        digest.update(bits(independent(t,slab)))
                    self.assertEqual(predictions[f],digest.hexdigest())

    def test_precompute_complete(self):
        source = [bits(x) for x in ranks(110,512)]
        env = {th.ex.KEY:"true","ASCEND_RT_VISIBLE_DEVICES":"0,1,2,3"}
        step = dict(step=48,layer=19,rows=7722,metadata=["x"]*4)
        widths = (100,103,104,105)
        labels = tuple(f"{dst}_n{n}" for _,dst in th.EDGES for n in widths)
        with patch.object(th.model,"WIDTH",512),patch.object(th,"WIDTHS",widths),\
                patch.object(th,"TESTS",widths[:2]),patch.object(th,"CONTROLS",widths[2:]),\
                patch.object(th,"CASES",labels),patch.object(th.cross,"plan",return_value=(
                    dict(env=env,pin="cross"),step,th.model.TREES[:12])),\
                patch.object(th.model,"raw",side_effect=lambda root,frame,i,src:source[i]):
            job = th.plan(None)
            self.assertEqual(sum(len(x) for x in job["predictions"].values()),24)
            pin = job.pop("pin")
            self.assertEqual(pin,th.ex.identity(job))

    def test_native_prefixes_only(self):
        class Array(np.ndarray):
            def to(self,_):
                return self
            def data_ptr(self):
                return self.ctypes.data
            def clone(self):
                return self.copy()
            def is_contiguous(self):
                return self.flags.c_contiguous
        t = SimpleNamespace(from_numpy=lambda x:x.view(Array),bfloat16=np.uint16)
        source = np.arange(7722*4,dtype=np.uint16).reshape(7722,4)
        calls = []
        def collective(x):
            self.assertEqual(len(x),th.WIDTHS[len(calls)])
            np.testing.assert_array_equal(x,source[:len(x)])
            x[:] ^= 5
            calls.append(len(x))
        original = source.copy()
        with patch.object(th.ex,"bf16_bits",lambda t,x,n:x.view(np.int16)):
            result = th.hardware(t,SimpleNamespace(all_reduce=collective),source,0)
        self.assertEqual(tuple(calls),th.WIDTHS)
        self.assertEqual(result,{n:sha256(original[:n]^5).hexdigest() for n in th.WIDTHS})
        np.testing.assert_array_equal(source,original)

    def test_all_outcomes_and_failed_controls(self):
        job = job_fixture()
        for f in th.FORMULAS:
            r = records(job,f)
            report = th.assess(job,r)
            self.assertEqual(report["unique_exact_formula"],f)
            self.assertTrue(report["passed"])
            for name,score in report["scores"].items():
                self.assertEqual(score["matched"],8 if name == f else 4)
            for x in r:
                x["observed"]["ar2_n7318"] = "0"*64
            self.assertEqual(th.assess(job,r)["failure"],"no_matching_geometry")
            for x in r:
                x["observed"]["ar1_n7310"] = "0"*64
            self.assertEqual(th.assess(job,r)["failure"],"control_mismatch")
            r[1]["observed"]["ar1_n7311"] = "0"*64
            with self.assertRaisesRegex(RuntimeError,"rank outputs"):
                th.assess(job,r)

    def test_uninformative_plan_and_missing_digest(self):
        job = job_fixture()
        p = job["predictions"]
        bad = deepcopy(p)
        bad["ar1_n7306"]["original"] = bad["ar1_n7306"]["tp4_k64"]
        with self.assertRaisesRegex(RuntimeError,"uninformative"):
            th.discriminate(bad)
        del p["ar2_n7318"]
        with self.assertRaisesRegex(RuntimeError,"incomplete"):
            th.discriminate(p)

    def test_pending_and_release(self):
        job = job_fixture()
        with TemporaryDirectory() as temp,patch.object(th.ex.runner.tw_inputs,"private"),\
                patch.object(th,"plan",return_value=job) as cpu:
            owner = Path(temp)
            root = owner/th.model.CAPTURE/"candidate"
            out = owner/"results"
            folder = out/"true"
            folder.mkdir(parents=True)
            (out/"true.rc").write_text("0\n")
            (out/"true.log").write_text("ok\n")
            (out/"plan.json").write_text(json.dumps(job))
            for i,r in enumerate(records(job,"tp4_k64")):
                (folder/f"rank-{i}.json").write_text(json.dumps(r))
            pending = th.audit(root,out,job["pin"])
            cpu.assert_not_called()
            self.assertTrue(pending["passed"])
            (out/"verdict.json").write_text(json.dumps(pending))
            (owner/"exit_code").write_text("0")
            self.assertEqual(pending,th.audit(root,out))
            cpu.assert_called_once_with(root)
            modified = deepcopy(job)
            modified["predictions"]["ar1_n7306"]["tp4_k64"] = "a"*64
            (out/"plan.json").write_text(json.dumps(modified))
            with self.assertRaisesRegex(RuntimeError,"plan digest"):
                th.audit(root,out)
            (out/"true.rc").write_text("1")
            self.assertFalse(th.audit(root,out)["passed"])

    def test_main_scoped_runtime(self):
        shell = (th.HERE/"tree_hold22.sh").read_text()
        self.assertIn("QWEN_RUN_EVIDENCE:?",shell)
        self.assertEqual(shell.count("PYTHONNOUSERSITE=1"),1)
        self.assertIn('env PYTHONNOUSERSITE=1 HCCL_DETERMINISTIC=true "$1" -B -m torch.distributed.run',shell)
        self.assertIn('exec env -u PYTHONNOUSERSITE python3 -B',shell)
        self.assertIn('cat "$plan" >"$out/plan.json"',shell)
        self.assertNotIn("strict",shell)
        self.assertIn("--nproc-per-node=4 --max-restarts=0",shell)


if __name__ == "__main__":
    unittest.main()
