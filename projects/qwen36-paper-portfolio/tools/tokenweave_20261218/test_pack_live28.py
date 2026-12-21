"""Deployment guard checks, no model server or NPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pack_live28 as m


class Gate(unittest.TestCase):
    def test_isolated_plugin(self):
        env={"__file__":"tw_observe.py"}
        exec(m.render("a"*64),env)
        self.assertEqual(m.sha(env["_PACK28_SRC"]),m.PINS["pack28.py"])
        self.assertIsNot(env["register"],env["_before_pack28"])
        self.assertNotIn("pack",env)

    def test_real_worker_required(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            for k in ("q38_observe","q38_pack28"):
                (root/k).mkdir()
            for rank in range(4):
                record=dict(rank=rank,physical=rank+2,pid=rank+20,source="abc",packer=m.PINS["pack28.py"],
                            layers=63,exact_roundtrips=63,source_format=2,destination_format=29,
                            last_layer=63,dtype="bfloat16",untouched_registered_tensors=200,
                            shape=[8704,5120],names=[f"model.layers.{j}.mlp.gate_up_proj.weight" for j in range(63)])
                path=root/"q38_pack28"/f"rank-{rank}.json"
                path.write_text(json.dumps(record))
                (root/"q38_observe"/f"sample-{rank}.jsonl").write_text(json.dumps(dict(pid=rank+20))+"\n")
            self.assertEqual(len(set(m.receipts(root,"abc"))),4)
            for k,v in (("pid",100),("shape",[8192,5120]),("exact_roundtrips",62),
                        ("destination_format",2),("names",record["names"][:62])):
                path.write_text(json.dumps({**record,k:v}))
                with self.assertRaises(ValueError):
                    m.receipts(root,"abc")
