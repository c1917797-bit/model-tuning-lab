"""Check separation of the observer, scoring and service input."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import state350 as c


class Controller(unittest.TestCase):
    def spec(self,root,flag,answer,create):
        common=dict(argv_template=["vllm","--port","1"])
        t=SimpleNamespace(k=32,h=SimpleNamespace(BASE="ascend"),
                          env={"VLLM_PLUGINS":"ascend"},d=root)
        payload={"tw_wave.py":b"wave","tw_observe.py":b"observer","tw_capture.py":b"trace"}
        bag=t,dict(runtime=dict(common_server=common),common="same"),answer,["order"],payload,dict(sources41={})
        with patch.object(c.n,"profile",return_value=common),patch.object(c.dep,"files",return_value={}):
            return c.entry(bag,root/flag,12345,"staging","lease",create)

    def test_legacy_answers_not_served(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"Bobs").mkdir()
            first=self.spec(root,"Bobs",{"response":"sentinel-secret"},True)
            again=self.spec(root,"Bobs",{"response":"alternative"},False)
            self.assertEqual(first,again)
            spec,env=first
            self.assertFalse(spec["formal"])
            self.assertNotIn("sentinel-secret",json.dumps(first))
            self.assertEqual(spec["argv"],["vllm","--port","12345"])
            self.assertEqual(env["VLLM_PLUGINS"],"ascend,q38_wave,q38_observe,q38_weave")
            self.assertEqual(env["Q38_WEAVE_MODE"],"measure")
            self.assertEqual(spec["wheel"]["sha256"],c.WHEEL)
            (root/"Bobs/site/tw_wave.py").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                self.spec(root,"Bobs",None,False)

    def test_observer_cannot_run_as_normal_service(self):
        with TemporaryDirectory() as tmp:
            for role in ["native","candidate","Aobs"]:
                with self.assertRaises(ValueError):
                    self.spec(Path(tmp),role,None,True)


if __name__=="__main__":
    unittest.main()
