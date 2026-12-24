"""Exercise S168 recovery without an inference service or NPU."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import score168 as m
import resume168 as ctl
import serial142 as series


class Recovery(unittest.TestCase):
    def test_existing_receipt(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"A.json"
            x={"tokens":3}
            m.record(p,x,False)
            with self.assertRaises(FileExistsError):
                m.record(p,x,False)
            with patch.object(m,"pin") as verify:
                m.record(p,x,True)
                verify.assert_called_once_with(p,m.TRANSPORT)
                with self.assertRaises(ValueError):
                    m.record(p,{"tokens":4},True)
            self.assertEqual(m.q.read(p),x)

    def test_second_setup_is_not_allowed(self):
        with TemporaryDirectory() as tmp,ExitStack() as stack:
            n=Path(tmp).resolve()
            owner=n/"tw142-s015b.test"
            owner.mkdir()
            t=SimpleNamespace(ctx=SimpleNamespace(scope=m.q.R))
            bundle=(t,object())
            def once(d):
                if t.ctx.scope!=m.q.R:
                    raise ValueError("transport drift")
                return bundle
            def collect(d,p,i,a,o):
                self.assertIs(series.catalog_for(d),bundle)
                with self.assertRaises(ValueError):
                    series.catalog_for(n)
                self.assertEqual((o,p,i,a,t.ctx.scope),(owner,n,15,"B",n))
                return {"scored":[{"length":2}]}
            stack.enter_context(patch.object(m.r,"N",n))
            stub=stack.enter_context(patch.object(series,"catalog_for",side_effect=once))
            stack.enter_context(patch.object(series,"selected",return_value=(t,None)))
            stack.enter_context(patch.object(series,"plan",return_value={}))
            stack.enter_context(patch.object(series,"reopen",return_value=(
                {},[(None,[2,7],"")],[{"finish_reason":"stop"}])))
            stack.enter_context(patch.object(m.q.grade,"collect",side_effect=collect))
            result=m.score64(64,15,"B","score",{"plan":{}},n)
            stub.assert_called_once_with(m.q.D)
            self.assertNotIn("tokens",result)
            self.assertEqual(m.q.read(n/"B.json")["tokens"],2)
            with self.assertRaises(ValueError):
                m.score64(64,15,"B","run",{"plan":{}},n)

    def test_continuation_routes_only_scoring(self):
        with TemporaryDirectory() as tmp,ExitStack() as stack:
            n=Path(tmp)
            for k in (32,64):
                p=n/str(k)/"part-015"
                p.mkdir(parents=True)
                name=ctl.r.tag(k,15,"A")+".test"
                (n/name).mkdir()
                (n/name/"ended_target_clock").write_text("2026-12-24T09:10:00+00:00")
                m.q.save(n/name/"exit_code",0)
                m.q.save(p/"A.score.json",dict(owner=name,arm="A",scored=[{}]*128))
                m.q.save(p/"compare.json",dict(non_regression=True))
                m.q.save(p.parent/"catalog.json",dict(records=[{}]*16))
            arms=[]
            def run(code,k,i,a,rec,ready):
                arms.append((k,i,a))
                return ready+700
            def after(code):
                self.assertEqual(ctl.r.first(),{32:16,64:16})
                for k in (32,64):
                    for mode in ("run","score","check"):
                        args=ctl.r.invoke(code,k,16,"A",mode)
                        self.assertEqual(Path(args[2]).name,
                            "score168.py" if (k,mode)==(64,"score") else "renew164.py")
                return "checked"
            for obj,name,value in ((ctl,"guard",None),(ctl,"pin",None),
                    (ctl.r,"first",{32:15,64:15}),(ctl.r,"check",None),
                    (ctl.sp,"run",None),(ctl.r,"seal",True)):
                stack.enter_context(patch.object(obj,name,return_value=value))
            stack.enter_context(patch.object(ctl.r,"N",n))
            stack.enter_context(patch.object(ctl.r,"arm",side_effect=run))
            stack.enter_context(patch.object(ctl.r,"schedule",side_effect=after))
            self.assertEqual(ctl.resume("key"),"checked")
            self.assertEqual(arms,[(32,15,"B"),(64,15,"B")])
            (n/"tw151-c015b.live").mkdir()
            with self.assertRaises(ValueError):
                ctl.resume("key")
