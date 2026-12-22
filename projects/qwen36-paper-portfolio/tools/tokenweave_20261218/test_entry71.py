"""Integration guards for S71. No model or NPU access."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import entry71 as e


class TestGate(unittest.TestCase):
    def setUp(self):
        plugins={"tw_observe.py":"O38","tw_live.py":"resident","vtc22.py":"guard"}
        env={"VLLM_PLUGINS":"ascend,q38_observe,q38_weave"}
        pin=e.PINS["observe38.py"]
        self.old=dict(arm="B",free_admission=True,ordered_api_only=False,formal=False,
                      simultaneous=True,length=65536,bs=32,output=512,binding=None,
                      observer="O38",plugins=plugins,env=env,launcher=pin,prior={"proof":1})
        self.before=dict(launcher_sha=pin,plugin_env=env,plugin_hashes=plugins,
                         stack_verification={"proof":1},argv=["serve"],window_sha="lease")
        self.after=deepcopy(self.before)
        self.after.update(launcher_sha=e.digest(e.__file__))
        self.after["plugin_hashes"]["tw_observe.py"]="O71"

    def test_extensions_only(self):
        e.check_plan(self.old,self.before,self.after)
        for key,bad in (("plugin_env",{}),("argv",["serve","--num-gpu-blocks-override","1"]),
                        ("window_sha","different"),("launcher_sha","other"),
                        ("stack_verification",None)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                e.check_plan(self.old,self.before,dict(self.after,**{key:bad}))
        for plug,bad in (("tw_live.py","new"),("vtc22.py","unchecked"),("tw_observe.py","O38")):
            new=deepcopy(self.after)
            new["plugin_hashes"][plug]=bad
            with self.subTest(name=plug),self.assertRaises(ValueError):
                e.check_plan(self.old,self.before,new)

    def test_no_borrowed_round_or_steering(self):
        for key,bad in (("arm","A"),("binding",{}),("ordered_api_only",True),
                        ("formal",True),("prior",{}),("output",256),("simultaneous",False)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                e.check_plan(dict(self.old,**{key:bad}),self.before,self.after)

    def test_stamp(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve()
            owner=root/"tw71-c64.abcdefgh"
            owner.mkdir()
            ctx=NS(scope=root,env_sha="env")
            (root/"plan.json").write_bytes(b"p")
            (root/"launch.sha256").write_bytes(b"m")
            with patch.object(e,"HERE",root):
                orig=e.stamp(ctx,owner)
                (root/"plan.json").write_bytes(b"P")
                self.assertNotEqual(orig,e.stamp(ctx,owner))
                other=root/"tw38-statea.abcdefgh"
                other.mkdir()
                with self.assertRaises(ValueError):
                    e.stamp(ctx,other)


if __name__=="__main__":
    unittest.main()
