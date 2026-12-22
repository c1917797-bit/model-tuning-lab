"""No NPU. Verify the only S42 candidate site change and longer S51 rendering."""
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

import extend51
import free52 as z
import test_q32free27 as prev


class Check(unittest.TestCase):
    def test_long_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)
            for name in ("fia49.py","relay49.sh"):
                shutil.copyfile(z.ROOT/name, t/name)
                (t/name).write_bytes((t/name).read_bytes().replace(b"\r\n",b"\n"))
            extend51.render(t)
            self.assertEqual(z.digest(t/"fia49.py"),
                             "2fa23330a0a8113a2ce285c3a655345cb7d3d9d56b3c04735fd37828ce807b02")
            self.assertEqual(z.digest(t/"relay49.sh"),
                             "2b348b6c16f7e6c9a9155d49777207eba46cb5c8168cb6c0ac900b91bdf372f6")
            with self.assertRaises(ValueError):
                extend51.render(t)

    def test_same_transport_and_candidate(self):
        prev.Launch.setUp(self)
        f=z.f
        def stage(setup):
            ctx = prev.old.old.Replay.context(self,32768)
            ctx.h.BASE = f.OBS.fc.BASE
            ctx.pins = {"timed_c32_client":f.pump.identity()["wire"]}
            ctx.prompts = [[i]*32768 for i in range(34)]
            ctx.sources42 = {"test":True}
            ctx.prior = {"verification_only":True}
            with patch.object(f.base,"setup",return_value=ctx):
                return setup(self.d/"pressure02","Bobs")
        old=stage(z.q.setup)
        new=stage(z.private(z.q.setup,render=z.transformed))
        plan,_=f.expected(old,Path("/plan/Bobs"),"Bobs",1)
        p,_=z.expected(new,Path("/plan/Bobs"),"Bobs",1)
        self.assertEqual(p["argv"],plan["argv"])
        self.assertEqual(p["plugin_env"],plan["plugin_env"])
        self.assertEqual(p["ingress41"],plan["ingress41"])
        self.assertTrue(p["simultaneous"] and p["free_admission"])
        self.assertEqual([k for k in p["plugin_hashes"]
                          if p["plugin_hashes"][k]!=plan["plugin_hashes"][k]],["tw_observe.py"])
        self.assertIs(z.read.__globals__["expected"],z.expected)
        header=dict(plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                    prior=old.prior,ingress41=plan["ingress41"])
        with patch.object(f,"read",return_value=header):
            self.assertFalse(z.frozen(new)["formal"])
            header["plugins"]={**header["plugins"],"tw_observe.py":"tampered"}
            with self.assertRaises(ValueError):
                z.frozen(new)
