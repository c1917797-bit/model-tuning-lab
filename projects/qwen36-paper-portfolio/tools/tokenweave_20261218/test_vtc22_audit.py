"""Local synthetic service receipts and the real pinned VTC deployment chain."""
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import alt_deploy as alt
import lean_depth
import lean_variant
import tri21_deploy
import vtc22 as vtc
import vtc22_audit as audit
import vtc22_coverage as coverage
import vtc22_deploy as gen


def load(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit(path, rows):
    path.write_text("".join(json.dumps(obj)+"\n" for obj in rows), encoding="utf-8")


class Receipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        depth, parent, cls.tri, cls.new = [cls.root/k for k in ("depth", "alt", "tri", "direct")]
        lean_variant.materialize(depth, lean_depth.render(alt.HERE,alt.HERE/"tw_lean.py",6,6),True)
        alt.deploy(depth,parent,True)
        tri = tri21_deploy.deploy(parent,cls.tri,True,False)
        if tri["manifest_sha256"] != gen.PARENT:
            raise ValueError("plain three-piece parent mismatch")
        cls.doc = gen.deploy(cls.tri,cls.new,True)

    def setUp(self):
        off = patch.object(sys, "dont_write_bytecode", True)
        off.start()
        self.addCleanup(off.stop)
        self.stage = self.root/self._testMethodName

    def test_build_and_check(self):
        self.assertEqual(self.doc, gen.deploy(self.tri, self.new, False))
        self.assertEqual(self.doc["files"]["vtc22.py"], audit.PIN)
        self.assertFalse(any((self.new/name).exists() for name in ("q64_live.py","q64_audit.py")))
        for mode in ("measure","verify"):
            item, = json.loads((self.new/(mode+".json")).read_bytes())["plugins"]
            self.assertEqual(item["files"],gen.SITE)
            self.assertEqual(item["module"], "tw_live")
            self.assertEqual(item["env"],{"Q38_WEAVE_MODE":mode,"Q38_WEAVE_DIR":"$TRACE"})
        with self.assertRaises(FileExistsError):
            gen.deploy(self.tri, self.new, True)
        gen.deploy(self.tri, self.stage, True)
        (self.stage/"vtc22.py").write_bytes(b"replacement")
        with self.assertRaises(ValueError):
            gen.deploy(self.tri, self.stage, False)

    def test_real_register_before_load_attach_after_load(self):
        for mode in ("verify", "measure"):
            with patch.dict(sys.modules), patch.dict(os.environ, {
                    "Q38_WEAVE_MODE":mode,"Q38_WEAVE_DIR":str(self.stage),
                    "HCCL_DETERMINISTIC":"true"}, clear=True):
                calls = []
                class Worker:
                    def load_model(self):
                        calls.append("load")
                        self.model_runner = NS()
                        return 57
                class Runner:
                    def _model_forward(self):
                        pass
                    def profile_run(self):
                        pass
                for name in ("tw_stream","tw_capture","tw_lean","vtc22"):
                    sys.modules[name] = load(self.new/(name+".py"))
                plugin = sys.modules["vtc22"]
                plugin.version = lambda n: "0.30.0"
                plugin.attach = lambda w,m,p: calls.append((w.model_runner,m,p))
                sys.modules["torch"] = NS()
                sys.modules["vllm.distributed"] = NS(get_tp_group=lambda:None)
                sys.modules["vllm_ascend.worker.worker"] = NS(NPUWorker=Worker)
                sys.modules["vllm_ascend.worker.model_runner_v1"] = NS(NPUModelRunner=Runner)
                tw = load(self.new/"tw_live.py")
                tw.version = plugin.version
                tw.register()
                registered = Worker.load_model
                self.assertEqual(registered._vtc22, (mode,self.stage/"vtc22"))
                tw.register()
                self.assertIs(registered, Worker.load_model)
                self.assertFalse(calls)
                worker = Worker()
                self.assertEqual(worker.load_model(), 57)
                self.assertEqual(calls, ["load",(worker.model_runner,mode,self.stage/"vtc22")])

    def fixture(self, mode="verify", special=None):
        stage = self.stage/mode
        b = stage/"candidate"
        d = b/"q38_weave"
        f = d/"vtc22"
        f.mkdir(parents=True)
        (b/"site").mkdir()
        pins = {}
        for k in gen.SITE:
            (b/"site"/k).write_bytes((self.new/k).read_bytes())
            pins[k] = self.doc["files"][k]
        spec = json.loads((self.new/(mode+".json")).read_bytes())
        emit(b/"ENTRY_PLAN.json",[dict(spec=spec, plugin_hashes=pins,
             baseline="ppas-q32-A-probe02.zpMY6PPS",simultaneous=True)])
        emit(stage/"exit_code",[0])
        emit(b/"cleanup.json",[dict(server_exit=0)])
        verify = mode == "verify"
        frames = [(1,7168,1,2)]*70
        if special:
            frames[:len(special)] = special
        schedule = [(1,8064,0,0),(0,0,1,2),*frames,(0,0,1,1)]
        (b/"server.stdout").write_text("".join(
            f"Iteration({i}): {p} context requests, {c} context tokens, {d} generation requests, "
            f"{g} generation tokens, iteration elapsed time: 47 ms\n"
            for i,(p,c,d,g) in enumerate(schedule,1)), encoding="utf-8")
        (b/"server.stderr").write_bytes(b"")
        for r in range(4):
            head = dict(rank=r,pid=87+r,buffers=6,restore="select",verify=verify,physical=r+2,
                        source=pins["tw_live.py"],core=pins["tw_lean.py"],
                        capture=pins["tw_capture.py"],reference=pins["tw_stream.py"])
            tw = [head]
            rows = [dict(event="init",mode=mode,sha=audit.PIN,native=vtc.PINS,pid=87+r,
                         physical=r+2,logical=r,rank=r),
                    dict(event="bound",rank=r,layers=list(vtc.LAYERS))]
            for p,c,dec,g in frames:
                n = c+g
                if 7168<=n<=8064 and n%2==0 and (verify or len(tw)==1):
                    tw.append(dict(step=len(tw),n=n,k=((n+576)//1152)*384,calls=63,
                                   **(dict(checks=189,failed=[]) if verify else {})))
                if g<=dec or c<=2*p:
                    continue
                spec = g-dec
                s = 2*spec
                rows.append(dict(event="mixed",step=len(rows)-1,rank=r,requests=p+dec,
                    scheduled=n,spec=spec,shape=[s,n-s,0,s],calls=list(vtc.LAYERS),
                    hits=list(vtc.LAYERS),fallback={},checked=48 if verify else 0,
                    failed=[],readbacks=1))
            emit(d/f"rank-{r}.jsonl",tw)
            emit(f/f"vtc22-{r}.jsonl",rows)
        a = load(self.new/"audit_live.py")
        report = a.inspect(stage,dict(plugins=["q38_weave"],graph_logs_present=True,
                              formal_comparison=False,measured_exact=19))
        report.update(owner=stage.name,report_sha256="1"*64)
        return stage, report

    def modify(self, stage, fn, ranks=range(4)):
        for r in ranks:
            f = stage/"candidate"/"q38_weave"/"vtc22"/f"vtc22-{r}.jsonl"
            rows = [json.loads(line) for line in f.read_bytes().splitlines()]
            fn(rows)
            emit(f,rows)

    def test_matching_reports(self):
        for mode in ("verify", "measure"):
            stage, report = self.fixture(mode)
            doc = audit.inspect(stage,report,mode)
            self.assertEqual(doc["direct_calls"],4*70*48)
            self.assertEqual(doc["verified_calls"],4*70*48 if mode=="verify" else 0)
            self.assertEqual(doc["completed_steps"],70)
            self.assertFalse(doc["formal"])

    def check_coverage(self, stage, report, change=None):
        direct = audit.inspect(stage, report, report["mode"])
        if change:
            change(direct)
        a,b = stage/"projection.json",stage/"direct.json"
        emit(a,[report])
        emit(b,[direct])
        return coverage.inspect(stage,a,b)

    def test_outcome_subsequence_and_short_step_checks(self):
        for mode in ("verify","measure"):
            stage, report = self.fixture(mode,[(1,2,1,2),(1,10,1,2),(1,7200,1,1),(1,11,1,2)])
            result = self.check_coverage(stage, report)
            self.assertEqual(result["steps"],68)
            self.assertEqual(result["mandatory_steps"],68)
            self.assertEqual(result["engine_steps"][:2],[4,6])
            self.assertEqual(result["coverage_pct"],100.0)
            self.assertEqual(result["pids"],[87,88,89,90])
            self.assertEqual(result["verified_calls"],4*68*48 if mode=="verify" else 0)
            self.assertTrue(result["all_observed_edges_direct"])
            self.modify(stage, lambda r:r[2].update(scheduled=13,shape=[2,11,0,2]))
            with self.assertRaisesRegex(ValueError,"shape"):
                self.check_coverage(stage, report)

    def test_truncation_even_if_all_ranks_agree(self):
        stage, report = self.fixture("measure")
        self.modify(stage,lambda rows:rows.pop())
        with self.assertRaisesRegex(ValueError,"shape"):
            self.check_coverage(stage,report)

    def test_matching_pid_reuse_across_ranks(self):
        stage, report = self.fixture()
        self.modify(stage,lambda rows:rows[0].update(pid=87),[1])
        f = stage/"candidate"/"q38_weave"/"rank-1.jsonl"
        events = [json.loads(line) for line in f.read_bytes().splitlines()]
        events[0]["pid"] = 87
        emit(f,events)
        with self.assertRaisesRegex(ValueError,"PID"):
            self.check_coverage(stage,report)

    def test_accounted_and_unaccounted_fallbacks(self):
        stage, report = self.fixture()
        def fallback(r):
            r.update(hits=[],checked=0,fallback={"unproven":48},readbacks=0,shape=None)
        self.modify(stage,lambda rr:fallback(rr[2]))
        result = self.check_coverage(stage,report)
        self.assertEqual(result["fallback_per_rank"],{"unproven":48})
        self.assertEqual(result["completed_steps"],69)
        self.assertFalse(result["all_observed_edges_direct"])
        self.assertAlmostEqual(result["coverage_pct"],100*69/70)
        self.modify(stage,lambda rr:[fallback(r) for r in rr[2:]])
        with self.assertRaisesRegex(ValueError,"zero direct"):
            self.check_coverage(stage,report)
        self.modify(stage,lambda rr:rr[2].update(fallback={"unproven":49,"unknown":-1}))
        with self.assertRaisesRegex(ValueError,"unaccounted"):
            self.check_coverage(stage,report)

    def test_stale_report_and_malformed_short_engine_step(self):
        stage, report = self.fixture()
        with self.assertRaisesRegex(ValueError,"direct audit"):
            self.check_coverage(stage,report,lambda doc: doc.update(verified_calls=0))
        f = stage/"candidate"/"server.stdout"
        f.write_bytes(f.read_bytes().replace(b"1 generation requests, 1 generation tokens",
                                            b"2 generation requests, 1 generation tokens"))
        with self.assertRaisesRegex(ValueError,"bad iteration"):
            self.check_coverage(stage,report)

    def test_replay_and_ambiguous_match(self):
        a = dict(requests=3,scheduled=7100,spec=1)
        b = dict(requests=3,scheduled=4,spec=1)
        cand = [(4,3,7100,None,False),(8,3,4,1,True)]
        self.assertEqual(coverage.align(cand,[b]),[8])
        self.assertEqual(coverage.align(cand,[a,b]),[4,8])
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            coverage.align([(3,3,7100,None,False),*cand],[a,b])
        with self.assertRaises(ValueError):
            coverage.align(cand,[b,a])

    def test_local_negative_controls(self):
        stage, report = self.fixture()
        for change in (dict(owner="unrelated"),dict(mode="measure"),dict(eligible_steps=0),
                       dict(boundary_checks=0),dict(pins={"vtc22.py":"a"*64})):
            with self.assertRaises(ValueError):
                audit.inspect(stage,dict(report,**change),"verify")
        for change in (lambda rows:rows[0].update(pid=0),lambda rows:rows[0].update(sha="a"*64),
                       lambda rows:rows[1]["layers"].pop(),lambda rows:rows[2].update(failed=[1]),
                       lambda rows:rows[2].update(checked=1),lambda rows:rows[2].update(readbacks=0),
                       lambda rows:rows[2].update(shape=[2,7168,0,1]),lambda rows:rows.pop()):
            path = stage/"candidate"/"q38_weave"/"vtc22"/"vtc22-2.jsonl"
            data = path.read_bytes()
            self.modify(stage,change,ranks=[2])
            with self.assertRaises(ValueError):
                audit.inspect(stage,report,"verify")
            path.write_bytes(data)


if __name__ == "__main__":
    unittest.main()
