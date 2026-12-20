"""Local synthetic receipts for the Q64 stack. No accelerator, model or private inputs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import lean_variant
import q64_audit as qa
import stack22
import stack64_coverage22 as cov
import test_vtc22_audit as fixture
from test_vtc22_audit import emit, load
from vtc22_coverage import read, rows, sha


class Stack64(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the actual composition and its standalone VTC audit.
        Receipt = fixture.Receipt
        Receipt.setUpClass()
        cls.addClassCleanup(Receipt.doClassCleanups)
        cls.files = stack22.render(Receipt.tri)
        path = Receipt.root/"stack"
        path.mkdir()
        for name,data in cls.files.items():
            (path/name).write_bytes(data)
        cls.audit = load(path/"vtc22_audit.py")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_exact_five_file_abi(self):
        self.assertEqual({name:sha(self.files[name]) for name in cov.SITE},cov.SITE)
        here = Path(__file__).parent.resolve()
        f = lean_variant.render(here,here/"tw_lean.py","select",6,6)
        for k,pin in (("q64_live.py",cov.LIVE),("q64_audit.py",cov.AUDIT)):
            raw = f[k].replace(b"((n+23)//24)*12",b"((n+576)//1152)*384")
            self.assertEqual(sha(raw.replace(json.dumps(lean_variant.FILES).encode(),
                                             json.dumps(list(cov.SITE)).encode())),pin)

    def fixture(self,name="verify",previous=None,rows0=8000):
        mode = "verify" if previous is None else "measure"
        verify = mode=="verify"
        root = self.root/name
        b = root/"candidate"
        d = b/"q38_weave"
        f = d/"vtc22"
        f.mkdir(parents=True)
        (b/"site").mkdir()
        for k in cov.SITE:
            (b/"site"/k).write_bytes(self.files[k])
        proof = None if verify else dict(owner=previous.name,plugin_hashes=cov.SITE,manifest_sha256="b"*64,
                                         exact_streams=8,measured_exact=6)
        plan = dict(arm="B",spec=json.loads(self.files[mode+".json"]),plugin_hashes=cov.SITE,
                    launcher_sha=cov.LIVE,auditor_sha=cov.AUDIT,mp_sha=cov.MP,
                    baseline=qa.BASELINE,baseline_manifest=qa.A_LIST,simultaneous=True,profiling=False,
                    pins=dict(prompts=qa.FROZEN,launcher=cov.CAP),input_override=[32768,65536],
                    ceiling=8064,formal_comparison=False,verification=proof)
        emit(b/"ENTRY_PLAN.json",[plan])
        emit(root/"exit_code",[0])
        (root/"SHA256SUMS").write_text(qa.digest(root/"exit_code")+"  ./exit_code\n")
        emit(b/"pid.json",[dict(pid=73,start_ticks=1)])
        emit(b/"cleanup.json",[dict(pid=73,server_exit=0)])
        seq = ([(1,8000,0,0)]*8+[(1,1536,0,0),(0,0,1,2)])*2
        seq += [(1,8000,0,0)]*260
        seq += [(1,rows0,2,4),(1,8000,2,4),(1,2,2,4),(1,9150-rows0,2,4),
                (0,0,2,7172),(0,0,2,4)]
        log = "\n".join(f"Iteration({i}): {p} context requests, {c} context tokens, {r} generation "
                        f"requests, {g} generation tokens, iteration elapsed time: 1000 ms"
                        for i,(p,c,r,g) in enumerate(seq,1))
        (b/"server.stdout").write_text(log,encoding="utf-8")
        (b/"server.stderr").write_bytes(b"")
        geometry = dict(steps=266,context_rows=2097152,warmup_context_rows=131072,
                        excess_context_rows=0,capture_reported=True,graph_logged=True)
        hits,timing = qa.timeline(log,geometry)
        hashes = {}
        wanted = hits if verify else hits[:1]
        layers = list(self.audit.v.LAYERS)
        for r in range(4):
            head = dict(rank=r,pid=87+r,buffers=6,restore="select",verify=verify,physical=r+2,
                        source=cov.SITE["tw_live.py"],core=cov.SITE["tw_lean.py"],
                        capture=cov.SITE["tw_capture.py"],reference=cov.SITE["tw_stream.py"])
            tw = [head]
            for i,n in enumerate(wanted,1):
                tw.append(dict(step=i,n=n,k=((n+576)//1152)*384,calls=63,
                               **(dict(checks=189,failed=[],input_checks=189,input_failed=[]) if verify else {})))
            target = d/f"rank-{r}.jsonl"
            emit(target,tw)
            hashes[target.name] = qa.digest(target)
            v = [dict(event="init",mode=mode,sha=self.audit.PIN,native=self.audit.v.PINS,
                      pid=87+r,physical=r+2,logical=r,rank=r),
                 dict(event="bound",rank=r,layers=layers)]
            for p,c,dec,g in seq[-6:]:
                if (p and c<=2) or (not p and g<=2*dec):
                    continue
                n = c+g
                spec = 2 if p else 1
                s = 2*spec
                v.append(dict(event="mixed",step=len(v)-1,rank=r,requests=p+dec,
                              scheduled=n,spec=spec,shape=[s,n-s,0,s],calls=layers,hits=layers,
                              fallback={},checked=48 if verify else 0,failed=[],readbacks=1))
            emit(f/f"vtc22-{r}.jsonl",v)
        w = dict(mode=mode,trace_sha256=hashes,observed_steps_per_rank=len(wanted),
                 observed_layers_per_rank=63*len(wanted),first_hit_only=not verify,
                 same_input_boundary_checks=4*189*len(wanted) if verify else 0,
                 boundary_scope=["res2","norm2","q"] if verify else [])
        common = dict(warm_apc=[0,0],measured_apc=0,peak_http_inflight=32,geometry=geometry)
        report = dict(owner=root.name,mode=mode,formal_comparison=False,diagnostic_only=True,
                      plugin_hashes=cov.SITE,prompts_sha=qa.FROZEN,verification=proof,workers=w,
                      manifest_sha256="b"*64,A=dict(common,arm="native"),
                      B=dict(common,arm="candidate",wall_s=266,**timing),measured_exact=6,
                      exact_streams=8,first_differences=[dict(key=str(i),first_difference=9) for i in range(26)])
        emit(root/"report.json",[report])
        return root

    def audit_case(self,root,modify=None):
        report = root/"report.json"
        proj = cov.projection(root,report)
        direct = self.audit.inspect(root,proj,proj["mode"])
        if modify:
            modify(direct)
        emit(root/"direct.json",[direct])
        return cov.inspect(root,report,root/"direct.json")

    def edit_worker(self,root,fn,ranks=range(4)):
        for r in ranks:
            f = root/"candidate"/"q38_weave"/"vtc22"/f"vtc22-{r}.jsonl"
            data = rows(f.read_bytes())
            fn(data)
            emit(f,data)

    def test_dynamic_guards_verify_measure_and_replay(self):
        v = self.fixture()
        m = self.fixture("measure",v)
        for root in (v,m):
            ans = self.audit_case(root)
            self.assertEqual(ans["engine_steps"],[281,282,284,285])
            self.assertEqual(ans["mandatory_steps"],3)
            self.assertEqual(ans["projection"]["eligible_steps"],3)
            self.assertEqual(ans["projection"]["measured_http_exact"],6)
            self.assertEqual(ans["projection"]["actual_input_checks"],3*189*4 if root==v else 0)
            self.assertEqual(ans["direct_calls"],4*48*4)
            self.assertEqual(ans["verified_calls"],4*48*4 if root==v else 0)
            self.assertEqual(ans["coverage_pct"],100.0)
            self.assertFalse(ans["formal"])
        self.assertTrue(ans["prior_shape_coverage_complete"])

    def test_unverified_timing_shapes(self):
        v = self.fixture()
        m = self.fixture("measure",v,7998)
        ans = self.audit_case(m)
        self.assertFalse(ans["prior_shape_coverage_complete"])
        self.assertEqual(ans["unverified_projection_rows"],[8002])
        self.assertEqual(ans["unverified_vtc_shape_layer_count"],96)

    def test_external_cli_and_repeat_audit(self):
        helper = Path(cov.__file__).resolve()
        script = Path(self.audit.__file__).resolve()
        def run(*args,code=0):
            res = subprocess.run([sys.executable,"-B",*map(str,args)],cwd=self.root,capture_output=True)
            self.assertEqual(res.returncode,code,res.stderr)
            return res.stdout
        ver = self.fixture()
        for root,rc in ((ver,0),(self.fixture("measure",ver,7998),2)):
            report,proj,summary = (root/name for name in ("report.json","projection.json","vtc.json"))
            proj.write_bytes(run(helper,"projection",root,report))
            summary.write_bytes(run(script,root,proj))
            args = helper,root,report,summary
            result = run(*args,code=rc)
            self.assertEqual(run(*args,code=rc),result)
            self.assertEqual(json.loads(result)["direct_calls"],4*48*4)

    def test_wrong_short_step_and_all_rank_truncation(self):
        for i,fn in enumerate((lambda rr:rr.pop(4),lambda rr:rr[4].update(scheduled=1156,shape=[4,1152,0,4]))):
            v = self.fixture(str(i))
            self.edit_worker(v,fn)
            with self.assertRaises(ValueError):
                self.audit_case(v)

    def test_reject_replayed_totals_and_zero_hits(self):
        v = self.fixture()
        with self.assertRaisesRegex(ValueError,"VTC audit"):
            self.audit_case(v,lambda rec:rec.update(verified_calls=0))
        def fallback(rr):
            for r in rr[2:]:
                r.update(shape=None,hits=[],checked=0,fallback={"unproven":48},readbacks=0)
        self.edit_worker(v,fallback)
        with self.assertRaisesRegex(ValueError,"zero direct"):
            self.audit_case(v)

    def test_check_bound_projection_input_and_prior(self):
        v = self.fixture()
        m = self.fixture("measure",v)
        f = v/"candidate"/"q38_weave"/"rank-0.jsonl"
        events = rows(f.read_bytes())
        events[2]["input_failed"] = [34]
        emit(f,events)
        for root in (v,m):
            with self.assertRaisesRegex(ValueError,"input or boundary"):
                self.audit_case(root)

    def test_q32_owner_or_changed_report(self):
        v = self.fixture()
        f = v/"report.json"
        doc = read(f)
        for key,val in (("measured_apc",64512),("mixed_steps",70),("eligible_steps",272)):
            emit(f,[dict(doc,B=dict(doc["B"],**{key:val}))])
            with self.assertRaisesRegex(ValueError,"Q64 report"):
                self.audit_case(v)
        emit(f,[doc])
        path = v/"candidate"/"ENTRY_PLAN.json"
        emit(path,[dict(read(path),baseline="ppas-q32-A-probe02.zpMY6PPS")])
        with self.assertRaisesRegex(ValueError,"Q64 launch"):
            self.audit_case(v)


if __name__=="__main__":
    unittest.main()
