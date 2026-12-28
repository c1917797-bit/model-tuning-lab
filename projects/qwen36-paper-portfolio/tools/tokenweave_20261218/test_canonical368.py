"""Offline eligibility tests for the one-shot post-candidate witness."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import canonical368 as c
import chain368 as chain


class Eligibility(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.root=Path(stack.enter_context(TemporaryDirectory()))
        self.folder=self.root/"stable367"
        self.folder.mkdir()
        stack.enter_context(patch.multiple(c,B=self.folder,ROOT=self.root))
        stack.enter_context(patch.object(chain,"B",self.folder))
        stack.enter_context(patch.object(c.base,"terminal",lambda r,root,label,w:label))
        self.rows=[]
        for i in (1,2):
            name=c.job.label(64,i,c.PIN)
            item=dict(profile=64,owner=name+".owner",wheel=c.job.SHA,scheduler=name,
                      full_admission=True,http_matches_expected=True,tree="verified")
            if i==2:
                item["self"]=dict(same_packet_widths=True,same_frames=True,all_ids_equal=True)
            self.rows.append(item)
        self.r=SimpleNamespace(read=lambda p:json.loads(p.read_bytes()),
                               q=SimpleNamespace(runner=SimpleNamespace(tree=lambda _: "verified")))

    def save(self,arms=2):
        for i,row in enumerate(self.rows[:arms],1):
            for ext in ("json","readback"):
                (self.folder/f"q64-b{i}.{ext}").write_text(json.dumps(row))

    def test_complete(self):
        self.save()
        self.assertTrue(chain.eligible(self.r,None,64))

    def test_missing_arm(self):
        self.save(1)
        with self.assertRaises(ValueError):
            chain.eligible(self.r,None,64)
        self.rows[0]["full_admission"]=False
        self.save(1)
        self.assertFalse(chain.eligible(self.r,None,64))

    def test_drift(self):
        for key in ("same_frames","same_packet_widths","all_ids_equal"):
            with self.subTest(key=key):
                self.rows[1]["self"][key]=False
                self.save()
                self.assertFalse(chain.eligible(self.r,None,64))
                self.rows[1]["self"][key]=True
        self.rows[0]["http_matches_expected"]=False
        self.save()
        self.assertFalse(chain.eligible(self.r,None,64))

    def test_wrong_version_and_false_receipt(self):
        self.save()
        (self.folder/"q64-b2.readback").write_text("{}")
        with self.assertRaisesRegex(ValueError,"candidate evidence"):
            chain.eligible(self.r,None,64)
        self.rows[1]["wheel"]=c.job.PARENT
        self.save()
        with self.assertRaisesRegex(ValueError,"candidate evidence"):
            chain.eligible(self.r,None,64)


if __name__=="__main__":
    unittest.main()
