"""Exercise the one-shot adapter boundary without NPU or private inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import recover35 as r


def render_observer(h,f,pin):
    return base.setup(h,65536,f)  # injected by the same private namespace as on yyp


def prepare(h):
    frozen=h.parent/"natural-q64.QArrOr70/private/frozen.json"
    ctx=z.setup(h,frozen,"test")
    ctx.env["side"]="candidate"
    return ctx,None,None,frozen


class Recovery(unittest.TestCase):
    def test_once_and_isolated(self):
        with TemporaryDirectory() as path:
            root=Path(path)
            h=root/"device"/"pressure02"
            wd=h.parent/"tw19wd"
            owner=root/r.OWNER
            owner.mkdir()
            (owner/"exit_code").write_text("0")
            pins={"cycle35.py":r.SOURCE,"tw29-cyclec35-plan.json":r.PLAN,
                  r.OWNER+".evidence":r.LISTING,"SHA256SUMS":r.MANIFEST}
            baseline=SimpleNamespace(length=65536,env={},prompts=[[1]])
            with patch.object(r.c,"HERE",wd), patch.object(r.c,"verify"), \
                 patch.object(r,"digest",side_effect=lambda f:pins[f.name]), \
                 patch.object(r.z.base,"setup",side_effect=[baseline]) as init, \
                 patch.object(r.z,"setup",render_observer), patch.object(r.c,"prepare",prepare):
                local,b,_,_,f,_=r.contexts(h)
                a=local.setup(h,f,"test")
                self.assertEqual(a.env,{})
                self.assertEqual(b.env,{"side":"candidate"})
                self.assertIsNot(a,b)
                self.assertEqual(a.prompts,b.prompts)
                self.assertIsNot(a.prompts,b.prompts)
                init.assert_called_once_with(h,65536,f)
                with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                    local.setup(h,f.parent/"changed.json","test")
                pins["cycle35.py"]="drift"
                with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                    r.contexts(h)


if __name__=="__main__":
    unittest.main()
