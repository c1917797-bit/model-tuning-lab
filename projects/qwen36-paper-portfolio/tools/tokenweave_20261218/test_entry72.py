"""S72 non-credit and scope checks using synthetic metadata only."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import entry72 as e


class Native(unittest.TestCase):
    def plan(self, argv, ctx=None, role="Aobs"):
        original={"argv":argv,"launcher_sha":"old","schedule":"free","plugins":{"test":1}}
        with patch.object(e.parent,"expected",return_value=(original,{"files":True})):
            plan,tree=e.expected(ctx or NS(prior=None),Path("/plan/Aobs"),role,1)
        self.assertEqual(tree,{"files":True})
        self.assertEqual(original["argv"],argv)
        return plan

    def test_limit_is_only_change(self):
        plan=self.plan(["serve","--num-speculative-tokens","1"])
        self.assertEqual(plan["argv"][-2:],[e.OPTION,"892"])
        self.assertEqual(plan["schedule"],"free")
        self.assertEqual(plan["original_launcher_sha"],"old")
        self.assertEqual(plan["launcher_sha"],e.digest(e.__file__))

    def test_reject_already_bound_or_candidate(self):
        for arg in (e.OPTION,"--num_gpu_blocks_override=924"):
            with self.assertRaises(ValueError):
                self.plan(["serve",arg])
        with self.assertRaises(ValueError):
            self.plan(["serve"],role="Bobs")
        with self.assertRaises(ValueError):
            self.plan(["serve"],NS(prior={"candidate":True}))

    def test_mapping_is_distinct_from_state_and_stops_before_layout_change(self):
        def write(path,other):
            folder=path/"q38_cache41"
            folder.mkdir(parents=True)
            data=[dict(layout=i if i<4 or not other else 10,slots=i if not other else i+int(i>=2),
                       sequence=i,states=int(i==3 and other)) for i in range(1,6)]
            for rank in range(4):
                (folder/f"rank-{rank}.jsonl").write_text(
                    "{}\n"+"\n".join(map(json.dumps,data)),encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            a,b=Path(td)/"a",Path(td)/"b"
            write(a,False)
            write(b,True)
            for x in e.compare_mappings(a,b):
                self.assertEqual(x["layout_prefix"],3)
                self.assertEqual(x["combined_slots"],dict(first=2,last=3,count=2))
                self.assertEqual(x["state"]["first"],3)
                self.assertEqual(x["sequence"]["count"],0)

    def test_candidate_cannot_be_native(self):
        with self.assertRaises(ValueError):
            e.native_comparison([None]*3+[dict(candidate=False),{}],
                                [None]*3+[dict(candidate=True),{}])


if __name__=="__main__":
    unittest.main()
