"""Synthetic CPU checks for capture28. No live owner, weights, or serving required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import capture28 as cap
import obs_entry as base


class Holdout(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.root = home/"candidate"
        self.root.mkdir()
        (home/"window.json").write_text("{}")
        (home/"exit_code").write_text("0")
        (self.root/"cleanup.json").write_text('{"server_exit":0}')
        src = cap.HERE/"mp_run.py"
        if not src.is_file():
            src = cap.HERE.parent/"mixed_q38_20261218"/"mp_run.py"
        mp = base.q64.load(src,base.q64.MP)
        stage = cap.bind(mp.stage,HERE=cap.Bundle())
        cmd = ["--compilation-config",json.dumps(dict(mode=3,cudagraph_mode="FULL_DECODE_ONLY",
               pass_config=dict(enable_sp=False))),"--tensor-parallel-size","4","--dtype","bfloat16",
               "--max-num-batched-tokens","8064","--enable-prefix-caching","--speculative-config",
               json.dumps(dict(method="qwen3_5_mtp",num_speculative_tokens=1))]
        h = SimpleNamespace(sha=cap.pin,check=cap.check,BASE=base.fc.BASE,EXEC=home,command=lambda *x:cmd)
        ctx = SimpleNamespace(base=base,h=h,length=32768,original=[],mp=SimpleNamespace(stage=stage),
                              pins=dict(prompts=cap.original.PROMPT),env_sha="env",scope=home,
                              baseline=base.Q32)
        hdr,files = cap.expected(ctx,self.root,"candidate",1234)
        self.assertEqual(stage(h,self.root,hdr["spec"]),(hdr["plugin_env"],hdr["plugin_hashes"]))
        base.q64.check_site(self.root,files)
        (self.root/"ENTRY_PLAN.json").write_text(json.dumps(hdr))
        # Deliberately use non-training heights; tiny RAW files isolate hash
        # and metadata checks from NPU allocation and POSIX file permissions.
        self.heights = dict(zip(cap.LAYERS,(7186,7202,7724,7220)))
        (self.root/"server.stderr").write_text("")
        (self.root/"server.stdout").write_text("".join(
            f"Iteration({i}): 1 context requests, {self.heights.get(i,7186)-2} context tokens, "
            "1 generation requests, 2 generation tokens, iteration elapsed time: 1 ms\n"
            for i in range(1,57)))
        data = home/"tiny"
        data.write_bytes(b"fixture")
        for stub in (patch.object(cap.original,"private"),patch.object(cap.original,"raw",return_value=data)):
            stub.start()
            self.addCleanup(stub.stop)
        for rank in range(4):
            path = self.root/cap.PLUGIN/f"rank-{rank}"
            path.mkdir()
            for step,layer in cap.LAYERS.items():
                n = self.heights[step]
                meta = dict(step=step,layer=layer,rank=rank,logical=rank,physical=rank+2,pid=rank+10,
                            source=hdr["plugin_hashes"]["tw_frames.py"],pre=[0],q=[n-2,2],
                            starts=[1,32769],tp="tp:0",graphs=["graph"],errors=[],reductions=128,
                            env={"HCCL_DETERMINISTIC":"true"},
                            tensors={k:dict(shape=shape,fmt=2,sha256=cap.pin(data))
                                     for k,shape in cap.original.shapes(n,layer).items()})
                (path/f"{step}.json").write_text(json.dumps(meta))

    def test_hash_and_worker_agreement(self):
        plan = cap.plan(self.root)
        self.assertEqual([x["rows"] for x in plan["frames"]],list(self.heights.values()))
        self.assertEqual(plan,cap.plan(self.root,3))
        self.assertEqual(plan.pop("plan_sha"),cap.original.identity(plan))
        self.assertEqual(cap.original.LAYERS,cap.OLD)
        self.assertNotEqual(cap.PINS["tw_frames.py"],cap.SOURCES["tw_frames.py"])
        (self.root/"site"/"tw_frames.py").write_bytes((cap.LIB/"tw_frames.py").read_bytes())
        with self.assertRaisesRegex(RuntimeError,"deployed capture"):
            cap.plan(self.root)

    def test_reject_nz_and_raw_drift(self):
        for rank in range(4):
            path = self.root/cap.PLUGIN/f"rank-{rank}"/"18.json"
            meta = json.loads(path.read_bytes())
            meta["tensors"]["wup"]["fmt"] = 29
            path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(RuntimeError,"non-ND"):
            cap.plan(self.root)
        (self.root.parent/"tiny").write_bytes(b"drift")
        with self.assertRaisesRegex(RuntimeError,"RAW digest"):
            cap.plan(self.root)


if __name__=="__main__":
    unittest.main()
