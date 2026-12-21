"""CPU-only Q32 ordered API, real projection bytes and synthetic rank evidence."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cross26_order as o
import stack22
import test_stack_order22 as old
import test_launch22 as launcher
import test_vtc22_audit as fixture
from test_vtc22_audit import emit, load


class Replay(unittest.TestCase):
    def bind(self,obj,name,value):
        p=patch.object(obj,name,value)
        p.start()
        self.addCleanup(p.stop)

    def setUp(self):
        self.bind(launcher,"L",o.s.Q32)
        old.Replay.setUp(self)
        self.d=self.root/"deployment"
        self.d.mkdir()
        self.folder=self.d/"tw26c32"
        self.parent=self.d/"tw22stack"
        stack22.deploy(self.root/"tw21tl",self.parent,True)
        path=Path(__file__).resolve().with_name("cross26_build.py")
        self.bind(o,"PAPER",path.parent)
        self.assertEqual(o.digest(path),o.GENERATOR)
        self.gen=o.generator()
        self.doc=self.gen.deploy(self.parent,self.folder,route="logical",create=True)
        self.assertEqual(self.doc["manifest_sha256"],o.STACK)
        self.ctx=old.Replay.context(self,o.s.Q32)
        self.stage=old.Replay.stage.__get__(self)

    def native(self):
        owner,pin=old.Replay.files(self,self.ctx,"Aobs")
        p=patch.dict(o.s.free.obs.fc.INPUTS,{o.s.Q32:("input",pin,16128)})
        p.start()
        self.addCleanup(p.stop)
        a=o.s.free.obs.arm(self.ctx,owner,"Aobs")
        o.configure(self.ctx,a,"test",self.d)
        return a,pin

    def prior(self):
        class Folder:
            def __truediv__(inner,mode):
                self.assertEqual(mode,"verify")
                return self.root/(o.TAG+".mock")
        obj=fixture.Receipt("test_matching_reports")
        obj.stage,obj.new,obj.doc=Folder(),self.folder,self.doc
        with patch.dict(sys.modules,vtc22=load(self.folder/"vtc22.py")):
            audit=load(self.folder/"vtc22_audit.py")
        def extra(path,rows):
            if path.name.startswith("rank-"):
                for r in rows[1:]:
                    r.update(input_checks=189,input_failed=[])
            emit(path,rows)
        with patch.object(fixture,"audit",audit),patch.object(fixture,"emit",extra):
            root,report=obj.fixture()
        (root/"SHA256SUMS").write_text(o.digest(root/"exit_code")+"  exit_code\n")
        def write(suffix,value):
            path=self.folder/(o.TAG+suffix)
            emit(path,[value])
            return path
        general=write(".json",dict(plugins=["q38_weave"],graph_logs_present=True,
                      formal_comparison=False,measured_exact=19,exact_streams=21))
        report["report_sha256"]=o.digest(general)
        live=write("-audit.json",report)
        direct=write("-extra.json",audit.inspect(root,report,"verify"))
        proof=write("-coverage.json",self.gen.coverage(self.doc,root,live,direct))
        self.bind(o,"PRIOR",o.digest(proof))
        write("-http-exit",2)
        write("-coverage-exit",0)
        return root

    def test_api_and_no_false_credit(self):
        arm,pin=self.native()
        ctx=self.ctx
        plan,_=o.expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        self.assertEqual(plan["launcher_sha"],o.digest(o.__file__))
        self.assertEqual(plan["natural_replay"]["stack"],o.STACK)
        self.assertEqual(plan["plugin_hashes"]["tw_lean.py"],o.LEAN)
        self.assertEqual(o.digest(self.parent/"tw_lean.py"),o.PARENT_LEAN)
        self.assertNotEqual(o.LEAN,o.PARENT_LEAN)
        self.assertIsNone(plan["stack_verification"])
        with self.assertRaisesRegex(ValueError,"missing verification"):
            o.run(ctx)
        self.prior()
        o.bind_prior(ctx,self.d)
        self.assertEqual(ctx.prior["actual_input_checks"],4*70*189)
        self.assertEqual(ctx.prior["prior_free_http_exact"],21)
        with patch.object(o.s,"expected",o.expected):
            owner,new=old.Replay.files(self,ctx,"Bobs")
        self.assertEqual(pin,new)
        result=o.compare(ctx,arm,owner)
        self.assertFalse(result["free_admission"] or result["formal_performance"])
        self.assertTrue(result["gates"]["logical_core"])
        self.assertTrue(result["gates"]["events"])
        self.assertTrue(result["gates"]["layout"])
        self.assertFalse(result["gates"]["output"] or result["replay_exact"])
        self.assertEqual(result["alignment"]["http"]["measured_exact"],31)
        stale=owner/"Bobs"/"q38_weave"/"rank-3.jsonl"
        header,row=map(json.loads,stale.read_bytes().splitlines())
        header["core"]=o.PARENT_LEAN
        emit(stale,[header,row])
        with self.assertRaisesRegex(ValueError,"TW rank identity"):
            o.compare(ctx,arm,owner)

    def test_prior_receipts_and_deployment_drift(self):
        self.native()
        prior=self.prior()
        o.bind_prior(self.ctx,self.d)
        for suffix in (".json","-coverage.json","-audit.json","-extra.json","-http-exit","-coverage-exit"):
            path=self.folder/(o.TAG+suffix)
            before=path.read_bytes()
            doc=json.loads(before)
            if isinstance(doc,dict):
                doc["extra"]=1
            else:
                doc=2 if doc==0 else 0
            emit(path,[doc])
            with self.assertRaises(ValueError):
                o.bind_prior(self.ctx,self.d)
            path.write_bytes(before)
        path=prior/"candidate"/"q38_weave"/"rank-1.jsonl"
        rows=list(map(json.loads,path.read_bytes().splitlines()))
        rows[0]["core"]=o.PARENT_LEAN
        emit(path,rows)
        with self.assertRaises(ValueError):
            o.bind_prior(self.ctx,self.d)
        (self.folder/"tw_lean.py").write_bytes((self.parent/"tw_lean.py").read_bytes())
        with self.assertRaises(ValueError):
            o.deployment(self.folder)

    def test_equal_ids_also_need_the_full_event_trace(self):
        import test_observe
        ctx=self.ctx
        ctx.binding={}
        ctx.rendered={"tw_lean.py":o.LEAN}
        ctx.prior={"core_sha256":o.LEAN}
        ctx.keys=list(range(34))
        def observed(pid):
            frames,cases,shapes=test_observe.fixture(o.s.Q32)
            events,_,steps,summary=o.s.free.obs.bind(frames,cases,o.s.Q32,shapes)
            summary.update(sse_set_sha256=str(pid),weave=dict(core_sha256=o.LEAN,first_hit_only=True))
            return dict(release=1000+pid,pid=pid,summary=summary,
                        first=list(range(2,34)),dispatched=list(range(2,34)),
                        layout=[f["rows"] for f in frames],rows=list(cases.values()),
                        events=list(events.values()),steps=steps)
        a,b=observed(1),observed(2)
        def inspect(*args):
            return b,None,{"unverified_shape_layer_count":0},[]
        with patch.dict(o._compare.__globals__,inspect=inspect):
            result=o.compare(ctx,a,self.root)
            self.assertTrue(result["replay_exact"])
            self.assertFalse(result["formal"] or result["numerical_gate_passed"])
            b["events"][2][1]=b["events"][2][1]._replace(offset=42)
            failed=o.compare(ctx,a,self.root)
            self.assertTrue(failed["gates"]["output"])
            self.assertFalse(failed["gates"]["events"] or failed["replay_exact"])
