import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import site130
import window130 as w


class Audit(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def plan(self, plugins, role, mode=None, **extra):
        p = self.root/role
        p.mkdir()
        doc = dict(formal_comparison=False, plugin_env={"Q38_WEAVE_MODE":mode},
                   spec={"plugins":[dict(key=k) for k in plugins]},
                   simultaneous=True, profiling=False)
        doc.update(extra)
        (p/"ENTRY_PLAN.json").write_text(json.dumps(doc))
        return w.group(self.root)

    def test_measure_with_observer_is_diagnostic(self):
        self.assertEqual(self.plan(["q38_observe","q38_weave"], "Bobs", "measure"), "Bobs")

    def test_profiled_is_not_timing(self):
        with self.assertRaises(ValueError):
            self.plan(["q38_weave"], "candidate", "measure",profiling=True)

    def test_clean(self):
        self.assertEqual(self.plan(["q38_weave"], "candidate", "measure"),"measure")

    def test_unknown(self):
        with self.assertRaises(ValueError):
            self.plan(["q38_wave"],"candidate","measure")

    def test_gap(self):
        doc={"A":dict(wall_s=130,output_tok_s=16384/130),
             "B":dict(wall_s=110,output_tok_s=16384/110)}
        self.assertAlmostEqual(w.metrics(doc,100)["cycle_ms"],10000/1500)
        doc["B"]["wall_s"]=99
        with self.assertRaises(ValueError):
            w.metrics(doc,100)

    def write(self,rank,final=False,calls=16):
        item=dict(rank=rank,pid=100+rank,sha256="live",steps=1,calls=calls,
                  batches=[[13,25,calls]])
        name="ragged130" if final else "ragged130-first"
        (self.root/f"{name}-r{rank}.json").write_text(json.dumps(item))

    def result(self):
        return site130.calls(self.root,list(range(100,104)),"live")

    def test_rank_coverage(self):
        self.assertFalse(self.result()["witnessed"])
        for i in range(4):
            self.write(i)
        self.assertTrue(self.result()["witnessed"])
        self.assertFalse(self.result()["complete"])
        for i in range(4):
            self.write(i,True)
        self.assertTrue(self.result()["complete"])
        self.write(2,True,15)
        with self.assertRaises(ValueError):
            self.result()

    def test_missing_or_changed_site(self):
        self.write(0)
        with self.assertRaises(ValueError):
            site130.calls(self.root,list(range(100,104)),"stale")


if __name__=="__main__":
    unittest.main()
