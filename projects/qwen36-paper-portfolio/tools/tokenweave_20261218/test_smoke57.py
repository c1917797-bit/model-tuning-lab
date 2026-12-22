"""Offline S57 contracts. Rebuild the five-file S38 site and import its real
launcher and auditor. Private quality readers, clocks and service are doubles.
No model execution, network requests, generated answers or score claims.
"""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import alt_deploy
import guard23_deploy
import lean_depth
import lean_variant
import proof38
import smoke57 as s
import stack64_deploy22
import tri21_deploy
import vtc22_guard

HERE = Path(__file__).resolve().parent
OWNER = "tw53-m1.wDAnx3gO"


def performance(rate=116):
    def row(speed):
        return dict(wall_s=16384/speed,output_tok_s=speed,peak_http_inflight=32,
                    geometry=dict(context_rows=2097152))
    return (dict(owner=OWNER,diagnostic_only=True,measured_exact=5,A=row(100),B=row(rate),
                 plugin_hashes=proof38.SITE),
            dict(owner=OWNER,report_sha256=s.MEASURE,formal=False,audit_exit=2,measured_exact=5,
                 prior_shape_coverage_complete=True,exact_roundtrips=692,profiling=False,observer=False))


def wave():
    pairs=[]
    for i in range(32):
        n=342 if i<28 else 341
        item=dict(ordinal=i,prompt_tokens=n,score_frozen_smoke=i<6,task=s.SCORED[i%3])
        body=dict(model="qwen38-27b",max_tokens=2048,ignore_eos=False,temperature=0,seed=0,n=1,
                  top_p=1,return_token_ids=True,stream=False,prompt=[i]*n)
        pairs.append((item,body))
    return [pairs]


class Inputs(unittest.TestCase):
    def test_quality_request_is_not_the_performance_request(self):
        item,body=wave()[0][0]
        s.check_body(item,body)
        for k,bad in dict(model="other",max_tokens=512,ignore_eos=True,temperature=1,seed=1,
                          n=2,top_p=.5,return_token_ids=False,stream=True,prompt=[]).items():
            with self.subTest(key=k),self.assertRaisesRegex(ValueError,"request contract"):
                s.check_body(item,dict(body,**{k:bad}))

    def test_first_wave_selection_and_reader_paths(self):
        d=HERE/"D"
        u=d.parent.parent/"qwen38-v030-quality-full-ready.ERGCUUjW"
        plan=dict(probes=[dict(request_index_sha256=s.FROZEN)])
        batch=wave()
        wire=object()
        reader=NS(__file__=u/"native-mtp1-xdy1-quality-smoke.EM9ClHD8"/"quality_smoke_first_wave.py",
                  native=NS(__file__=u/"native-short-c32-calibration.2DmgjIX3"/"native_short_quality_c32.py"),
                  first_wave=lambda:(plan,wire,batch))
        with patch.dict(sys.modules,quality_smoke_first_wave=reader),patch.object(sys,"path",list(sys.path)),\
             patch.object(s,"pin") as pin:
            self.assertEqual(s.waves(d),(reader,wire,batch))
            self.assertEqual(pin.call_count,6)
            for i,changes in ((1,dict(ordinal=0)),(1,dict(task="MMLU")),
                              (6,dict(score_frozen_smoke=True)),(24,dict(prompt_tokens=1))):
                with patch.dict(batch[0][i][0],changes),self.assertRaisesRegex(ValueError,"sample set"):
                    s.waves(d)
            with patch.dict(batch[0][-1][1],ignore_eos=True),self.assertRaisesRegex(ValueError,"request"):
                s.waves(d)
            with patch.dict(plan["probes"][0],request_index_sha256="changed"),self.assertRaises(ValueError):
                s.waves(d)
            with patch.object(reader.native,"__file__","other"),self.assertRaises(ValueError):
                s.waves(d)

    def test_diagnostic_trigger_without_numerical_or_formal_credit(self):
        x,v=performance(115)
        s.check_perf(x,v)
        with self.assertRaisesRegex(ValueError,"trigger"):
            s.check_perf(*performance(114.999))
        for obj,changes in ((x,dict(owner="another")),(x,dict(diagnostic_only=False)),
                            (v,dict(formal=True)),(v,dict(report_sha256="changed")),(v,dict(audit_exit=0)),
                            (v,dict(measured_exact=32)),(v,dict(exact_roundtrips=691)),
                            (v,dict(prior_shape_coverage_complete=False)),(v,dict(profiling=True)),
                            (v,dict(observer=True)),(x["A"],dict(peak_http_inflight=31)),
                            (x["B"],dict(wall_s=1)),(x["B"]["geometry"],dict(context_rows=10940))):
            with self.subTest(changes=changes),patch.dict(obj,changes),self.assertRaises(ValueError):
                s.check_perf(x,v)

    def test_relay_requires_two_main_admissions_and_separate_audits(self):
        src=(HERE/"relay57.sh").read_text(encoding="utf-8")
        self.assertIn('tp4 "$tag" --',src)
        self.assertIn('timeout -k 95s 1410s',src)
        self.assertIn('plan "$D" | cmp - plan.json',src)
        self.assertIn('audit "$D" "$arm" "$owner"',src)
        self.assertIn('sha256sum --quiet -c "$list"',src)
        self.assertEqual([r for r in src.splitlines() if r.startswith("phase ")],
                         ['phase A "${tag}a" 0','phase B "${tag}b" "$(( $(date +%s)+310 ))"'])


def deploy(root):
    depth,alt,tri,base,guard,guarded,prior=[root/k for k in
        ("depth","alt","tri","tw22stack64","guard","tw23guard64","tw26c64")]
    lean_variant.materialize(depth,lean_depth.render(HERE,HERE/"tw_lean.py",6,6),True)
    alt_deploy.deploy(depth,alt,True)
    tri21_deploy.deploy(alt,tri,True)
    stack64_deploy22.deploy(tri,base,True)
    guard.mkdir()
    (guard/"vtc22.py").write_bytes(vtc22_guard.render(guard23_deploy.ALLOWED))
    guard23_deploy.deploy(base,guard,guarded,True)
    proof38.c.deploy(guarded,prior,True)
    site=root/"tw38-oracle.PYEzbwtI"/"site"
    site.parent.mkdir()
    proof38.o.deploy(prior,site,True)
    proof38.deployment(prior,site)
    return site


class Deployment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack=ExitStack()
        cls.addClassCleanup(stack.close)
        cls.d=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()/"D"
        cls.d.mkdir()
        site=deploy(cls.d)
        helper=HERE.parent/"q38_monthly_20261218"
        stack.enter_context(patch.dict(sys.modules))
        stack.enter_context(patch.object(sys,"dont_write_bytecode",True))
        stack.enter_context(patch.object(sys,"path",[str(site),str(helper),*sys.path]))
        for name in ("q64_live","q64_audit","run_arm","test_probe","audit_probe","ppas_probe"):
            sys.modules.pop(name,None)
        import q64_live as q
        import test_probe as tp
        cls.q=q
        cls.original=tp.legacy()
        cls.h=tp.run
        cls.mp=q.load(site/"mp_run.py",q.MP)
        cls.cap=q.load(HERE.parents[2]/"sparse-prefix-ascend"/"tools"/"capacity_q64.py",q.CAP)
        cls.site=site

    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        scope=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        (scope/"window.json").write_text("{}")
        env=self.h.environment()
        ctx=NS(scope=scope,h=self.h,cap=self.cap,original=self.original,mp=self.mp,
               env=env,env_sha=self.q.sha_env(env),pins=self.h.PINS,
               wire=NS(SSE_LINE_MAX=1048576,SSE_FILE_MAX=8388608))
        old,_=self.q.expected(ctx,scope/OWNER/"candidate","measure",8080,{"owner":"earlier"})
        self.records=[dict(ordinal=i) for i in range(32)]
        self.stats=dict(requests=32,cases=list(range(32)),peak_client_inflight=32,output_tokens=119)
        native=NS(verify_wave=Mock(return_value=self.stats),run_waves=Mock(return_value=["receipt"]))
        f=NS(ref=self.h.sha,native=native,objects=Mock(return_value=dict(records=self.records)))
        self.t=NS(q=self.q,h=self.h,ctx=ctx,old=old,f=f,batch=wave(),wire=object())

    def test_exact_five_file_site_and_setup(self):
        q,ctx=self.q,self.t.ctx
        for name,pin in stack64_deploy22.Q64.items():
            s.pin(self.site/name,pin)
        self.assertEqual(q.HERE,self.site)
        self.assertNotEqual(q.digest(HERE/"q64_live.py"),q.digest(self.site/"q64_live.py"))
        self.assertEqual(self.t.old["plugin_hashes"],proof38.SITE)
        self.assertEqual(self.h.sha(Path(self.h.__file__)),self.mp.SOURCES["run_arm.py"])
        # Rebuild the private evidence paths. Only synthetic report digests,
        # the missing quality reader and q.setup's external data are substituted.
        d=ctx.scope/"run"
        site=d/"tw38-oracle.PYEzbwtI"/"site"
        shutil.copytree(self.site,site)
        def fixture(path,value):
            path.parent.mkdir(parents=True,exist_ok=True)
            self.h.write(path,value)
            return self.h.sha(path)
        x,v=performance()
        timing=d/"tw53-timing.IG1UuPCn"
        measure=fixture(timing/"http.json",x)
        audit=fixture(timing/"verdict.json",dict(v,report_sha256=measure))
        a=fixture(ctx.scope/q.audit.BASELINE/"native"/"ENTRY_PLAN.json",q.common(ctx,8082))
        b=fixture(ctx.scope/OWNER/"candidate"/"ENTRY_PLAN.json",self.t.old)
        with patch.multiple(s,A=a,B=b,MEASURE=measure,AUDIT=audit),patch.dict(sys.modules),\
             patch.object(s,"waves",return_value=(self.t.f,self.t.wire,self.t.batch)),\
             patch.object(sys,"path",[str(site),*sys.path]):
            with self.assertRaisesRegex(ValueError,"unexpected site"):
                s.setup(d)
            for name in ("q64_live","q64_audit"):
                sys.modules.pop(name)
            import q64_live as archived
            with patch.object(archived,"setup",return_value=ctx):
                with patch.object(archived,"expected",return_value=(dict(self.t.old,port=9988),{})),\
                     self.assertRaisesRegex(ValueError,"reconstructed launch"):
                    s.setup(d)
                self.assertEqual(s.setup(d).old,self.t.old)
                (timing/"http.json").write_text("{}")
                with self.assertRaisesRegex(ValueError,"changed http.json"):
                    s.setup(d)

    def test_unmodified_A_and_B_only_site(self):
        t=self.t
        a,empty=s.make(t,"A",Path("/plan/native"),1)
        b,files=s.make(t,"B",Path("/plan/candidate"),1)
        self.assertEqual((a["argv"],a["base_env_sha"]),(b["argv"],b["base_env_sha"]))
        self.assertFalse(a["formal"] or b["formal"] or b["profiling"])
        self.assertEqual((a["plugin_env"],a["plugin_hashes"],empty),({},{},{}))
        self.assertEqual(b["plugin_hashes"],proof38.SITE)
        self.assertEqual(b["plugin_env"]["VLLM_PLUGINS"],self.h.BASE+",q38_weave")
        self.assertEqual(b["plugin_env"]["Q38_WEAVE_MODE"],"measure")
        self.assertTrue(files)
        self.assertIn("66048",a["argv"])
        self.assertIn("--enable-prefix-caching",a["argv"])
        self.assertNotIn("--enforce-eager",a["argv"])
        with self.assertRaisesRegex(ValueError,"arm"):
            s.make(t,"C",Path("/plan/other"),1)
        with patch.dict(t.old["plugin_hashes"],{"tw_live.py":"changed"}),\
             self.assertRaisesRegex(ValueError,"unmatched B"):
            s.make(t,"B",Path("/plan/candidate"),1)

    def execute(self,arm,fail=False):
        t=self.t
        owner=t.ctx.scope/("smoke-"+arm)
        owner.mkdir()
        root=owner/s.ROLES[arm]
        service=NS(pid=31415,poll=lambda:None,returncode=None)
        original=Path.read_text
        def read(path,*args,**kwargs):
            if path==Path("/proc/31415/stat"):
                return "31415 (mock process) S "+"0 "*18+"777"
            return original(path,*args,**kwargs)
        def stop(proc,folder):
            proc.returncode=0
            self.h.write(folder/"cleanup.json",dict(pid=proc.pid,server_exit=0))
        if fail:
            t.f.native.run_waves.side_effect=TimeoutError("fixture")
        with patch.multiple(t.h,owner_dir=Mock(return_value=owner),open_port=Mock(return_value=8177),
                            start=Mock(return_value=service),ready=Mock(),stop=Mock(side_effect=stop)),\
             patch.object(Path,"read_text",read),patch.object(s.signal,"signal"),\
             patch.dict(os.environ),redirect_stdout(StringIO()):
            if fail:
                with self.assertRaises(TimeoutError):
                    s.run(t,arm)
                self.assertFalse((root/"completed.json").exists())
            else:
                s.run(t,arm)
            t.h.stop.assert_called_once_with(service,root)
            _,env,cwd=t.h.start.call_args.args
            self.assertEqual(cwd,root)
            self.assertEqual("PYTHONPATH" in env,arm=="B")
            self.assertEqual(env["VLLM_PLUGINS"],t.h.BASE+(",q38_weave" if arm=="B" else ""))
            call=t.f.native.run_waves.call_args.args
            self.assertEqual(call[:5],(t.wire,t.batch,"http://127.0.0.1:8177/v1/completions",
                                      root,t.f.ref(root/"ENTRY_PLAN.json")))
        self.h.write(owner/"exit_code",0)
        (owner/"SHA256SUMS").write_bytes((self.h.sha(owner/"exit_code")+"  exit_code\n").encode())
        return owner,root

    def test_run_reopen_and_reject_incomplete_or_changed_receipts(self):
        for arm in ("A","B"):
            owner,root=self.execute(arm)
            read=lambda:s.reopen(self.t,arm,owner)
            plan,stats,records=read()
            self.assertEqual(plan["arm"],arm)
            self.assertEqual((stats,records),(self.stats,self.records))
            self.t.f.native.verify_wave.assert_called_with(self.t.wire,"receipt",root,1,
                                     self.t.batch[0],self.h.sha(root/"ENTRY_PLAN.json"))
            self.t.f.objects.assert_called_with("receipt",root/"wave-01","WAVE_END.json")
            for changes in (dict(peak_client_inflight=31),dict(requests=31),dict(cases=[1])):
                with patch.dict(self.stats,changes),self.assertRaisesRegex(ValueError,"incomplete C32"):
                    read()
            for filename,key,bad in (("completed.json","start_ticks",888),("cleanup.json","server_exit",1),
                                     ("ENTRY_PLAN.json","wave","other")):
                path=root/filename
                original=path.read_bytes()
                path.write_bytes(json.dumps(dict(self.h.read(path),**{key:bad})).encode())
                with self.assertRaises(ValueError):
                    read()
                path.write_bytes(original)
            if arm=="A":
                (root/"site").mkdir()
            else:
                (root/"site"/"tw_live.py").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"native site|plugin tree drift"):
                read()

    def test_failed_wave_still_stops_service(self):
        owner,_=self.execute("A",fail=True)
        (owner/"exit_code").write_text("1")
        with self.assertRaisesRegex(ValueError,"unfinished"):
            s.reopen(self.t,"A",owner)


if __name__=="__main__":
    unittest.main()
