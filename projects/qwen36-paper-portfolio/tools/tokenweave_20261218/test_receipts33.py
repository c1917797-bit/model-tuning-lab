import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import receipts33 as r


class Receipts(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        (self.p/"single-tw30-t0.earlier").mkdir()
        self.d = self.p/"single-tw30-t0.later"
        self.d.mkdir()
        (self.d/"admission.json").write_text(json.dumps(dict(boot_id="boot", mode="single", card=3,
            budget=340, at_boottime=10, latest_planned_end=470)))
        (self.d/"native_exit.json").write_text(json.dumps(dict(status=2,target_boottime=70)))

    def test_denial_then_success(self):
        self.assertEqual(r.admitted(self.p,"tw30-t0","boot",3,340,2), self.d.name)
        for args in (("bad",3,340,2),("boot",2,340,2),("boot",3,340,0)):
            with self.assertRaises(ValueError):
                r.admitted(self.p,"tw30-t0",*args)

    def test_duplicate(self):
        (self.p/"single-tw30-t0.earlier"/"admission.json").write_bytes((self.d/"admission.json").read_bytes())
        with self.assertRaises(ValueError):
            r.admitted(self.p,"tw30-t0","boot",3,340,2)
