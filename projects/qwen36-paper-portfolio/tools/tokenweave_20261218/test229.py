import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from placement229 import CPU, placement


class Placement(unittest.TestCase):
    def run_case(self,mode):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/"native"
            tasks=root/"task"
            for tid in (100,101):
                (tasks/str(tid)).mkdir(parents=True)
            data={100:{CPU,CPU+1},101:{CPU,CPU+1}}
            calls=[]
            def set_mask(tid,cpus):
                calls.append(tid)
                data[tid]=cpus
            def deliver(*args):
                self.assertEqual(args,("keep",))
                self.assertEqual(sorted(calls),[100,101])
                if mode=="drift":
                    data[101]={CPU+1}
                return "done"
            if mode=="unavailable":
                data[101]={CPU+1}
            ident=dict(core=100,start_ticks=17,workers=[(1,2),(3,4),(5,6),(7,8)])
            with patch("placement229.identify",return_value=(root,ident)), \
                 patch("placement229.info",return_value=(1,17,"core")), \
                 patch("placement229.os.sched_getaffinity",side_effect=data.get,create=True), \
                 patch("placement229.os.sched_setaffinity",side_effect=set_mask,create=True):
                receipt=root.parent/"placement.json"
                if mode=="ok":
                    self.assertEqual(placement(root,deliver,"keep"),"done")
                    self.assertEqual(json.loads(receipt.read_bytes())["after"]["tids"],[100,101])
                else:
                    with self.assertRaises(RuntimeError):
                        placement(root,deliver,"keep")
                    self.assertFalse(receipt.exists())
                    if mode=="unavailable":
                        self.assertFalse(calls)

    def test_isolation(self):
        for mode in ("ok","drift","unavailable"):
            with self.subTest(mode=mode):
                self.run_case(mode)
