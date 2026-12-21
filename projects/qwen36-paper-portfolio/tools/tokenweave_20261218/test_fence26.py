"""Pin and render the only extra intervention."""
from pathlib import Path
import unittest
from unittest.mock import patch

import test_order24 as fixture
import fence26 as f


class Site(unittest.TestCase):
    def test_single_intervention(self):
        old=f.r.render("1"*64)
        new=f.render("1"*64)
        self.assertEqual(new.count(b"t.npu.synchronize()"),old.count(b"t.npu.synchronize()")+1)
        additions=(b'    report["fences26"]=[]\n',
                   b'            if _thread26()==thread and not t.npu.is_current_stream_capturing():\n'
                   b'                t.npu.synchronize()\n'
                   b'                report["fences26"].append(layer)\n')
        for part in additions:
            self.assertEqual(new.count(part),1)
            new=new.replace(part,b'')
        self.assertEqual(new,old)

    def test_same_probe_on_both(self):
        fixture.Ordered.setUp(self)
        a,_=fixture.Ordered.native(self)
        p=self.ctx
        f.t.s.configure(p,a,None,"test",self.deploy)
        p.prompt=f.t.OBS.token_hash(p.prompts[f.t.I])
        p.rendered["tw_observe.py"]=f.w.sha(f.w.render(p.prompt))
        with patch.object(f.t.n,"A1",a["summary"]["owner"]):
            ctx=f.t.v.vanilla(p,a)
        with patch.object(f.t.v,"setup",return_value=(ctx,a,p)):
            native,_,parent=f.setup(None,None)
        for obj,role in ((native,"Aobs"),(parent,"Bobs")):
            plan,_=f.expected(obj,Path("/plan")/role,role,1)
            self.assertEqual(plan["launcher_sha"],f.digest(f.__file__))
            self.assertEqual(plan["plugin_hashes"]["tw_observe.py"],f.w.sha(f.render(p.prompt)))
            self.assertEqual("tw_live.py" in plan["plugin_hashes"],role=="Bobs")
            self.assertEqual(plan["natural_replay"]["pre_fia_fence"],list(range(3,64,4)))


if __name__=="__main__":
    unittest.main()
