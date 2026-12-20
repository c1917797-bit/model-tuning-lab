"""Replay synthetic Aobs/Bobs and a pinned Q32 full-only deployment on CPU."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import order24 as o
import stack22
import test_stack_order22 as old
import test_launch22 as launcher
import test_vtc22_audit as fixture
from test_vtc22_audit import emit, load


class Ordered(unittest.TestCase):
    def setUp(self):
        length=patch.object(launcher,"L",o.s.Q32)
        length.start()
        self.addCleanup(length.stop)
        old.Replay.setUp(self)
        self.d=self.root/"deployment"
        self.d.mkdir()
        self.folder=self.d/"tw24p32"
        stack22.deploy(self.root/"tw21tl",self.d/"tw22stack",True)
        self.doc=o.gen.deploy(self.d/"tw22stack",self.folder,"full",True)
        self.ctx=old.Replay.context(self,o.s.Q32)
        self.stage=old.Replay.stage.__get__(self)

    def native(self):
        owner,pin=old.Replay.files(self,self.ctx,"Aobs")
        ctx=self.ctx
        inputs=patch.dict(o.s.free.obs.fc.INPUTS,{o.s.Q32:("input",pin,16128)})
        inputs.start()
        self.addCleanup(inputs.stop)
        arm=o.s.free.obs.arm(ctx,owner,"Aobs")
        o.configure(ctx,arm,"test",self.d)
        return arm,pin

    def prior(self):
        class Paths:
            def __truediv__(inner,mode):
                self.assertEqual(mode,"verify")
                return self.root/"tw24-pv.mock"
        obj=fixture.Receipt("test_matching_reports")
        obj.stage,obj.new,obj.doc=Paths(),self.folder,self.doc
        with patch.dict(sys.modules,vtc22=load(self.folder/"vtc22.py")):
            audit=load(self.folder/"vtc22_audit.py")
        def extra(path,rows):
            if path.name.startswith("rank-"):
                for row in rows[1:]:
                    row.update(route24="full",ba_calls=0,full_calls=16,
                               input_checks=189,input_failed=[],ba_checks=0,ba_failed=[])
            emit(path,rows)
        with patch.object(fixture,"audit",audit),patch.object(fixture,"emit",extra):
            root,report=obj.fixture()
        (root/"SHA256SUMS").write_text(o.digest(root/"exit_code")+"  exit_code\n")
        def write(suffix,value):
            path=self.folder/(o.TAG+suffix)
            emit(path,[value])
            return path
        path=write(".json",dict(plugins=["q38_weave"],graph_logs_present=True,
                   formal_comparison=False,measured_exact=19,exact_streams=21))
        report["report_sha256"]=o.digest(path)
        live=write("-audit.json",report)
        direct=write("-extra.json",audit.inspect(root,report,"verify"))
        write("-coverage.json",o.gen.coverage(self.doc,root,live,direct))
        write("-http-exit",2)
        write("-coverage-exit",0)
        return root

    def test_controlled_candidate_and_no_credit_for_mismatch(self):
        arm,pin=self.native()
        ctx=self.ctx
        plan,_=o.expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        self.assertEqual(plan["launcher_sha"],o.digest(o.__file__))
        self.assertEqual(plan["natural_replay"]["stack"],o.STACK)
        self.assertEqual(plan["plugin_hashes"]["tw_live.py"],o.SITE["tw_live.py"])
        self.assertIsNone(plan["stack_verification"])
        with self.assertRaisesRegex(ValueError,"missing verification"):
            o.run(ctx)
        self.prior()
        o.bind_prior(ctx,self.d)
        self.assertEqual(ctx.prior["verified_full_calls"],4*70*16)
        self.assertEqual(ctx.prior["prior_free_http_exact"],21)
        with patch.object(o.s,"expected",o.expected):
            owner,new=old.Replay.files(self,ctx,"Bobs")
        self.assertEqual(pin,new)
        trace=owner/"Bobs"/"q38_weave"
        def change(count):
            for rank in range(4):
                path=trace/f"rank-{rank}.jsonl"
                head,row=map(json.loads,path.read_bytes().splitlines())
                row.update(route24="full",ba_calls=0,full_calls=count)
                emit(path,[head,row])
        change(16)
        result=o.compare(ctx,arm,owner)
        self.assertFalse(result["free_admission"] or result["formal_performance"])
        self.assertTrue(result["gates"]["full_only"])
        self.assertTrue(result["gates"]["events"])
        self.assertTrue(result["gates"]["layout"])
        self.assertFalse(result["gates"]["output"] or result["replay_exact"])
        self.assertEqual(result["alignment"]["http"]["measured_exact"],31)
        change(15)
        with self.assertRaisesRegex(ValueError,"incomplete full"):
            o.compare(ctx,arm,owner)

    def test_prior_receipts_and_deployment_drift(self):
        self.native()
        self.prior()
        ctx=self.ctx
        for suffix in ("-coverage.json","-audit.json","-http-exit"):
            path=self.folder/(o.TAG+suffix)
            before=path.read_bytes()
            doc=json.loads(before)
            if isinstance(doc,dict):
                doc["extra"]=1
            else:
                doc=0
            emit(path,[doc])
            with self.assertRaises(ValueError):
                o.bind_prior(ctx,self.d)
            path.write_bytes(before)
        (self.folder/"tw_live.py").write_text("raise RuntimeError('wrong')\n")
        with self.assertRaisesRegex(ValueError,"drift"):
            o.deployment(self.folder)


if __name__=="__main__":
    unittest.main()
