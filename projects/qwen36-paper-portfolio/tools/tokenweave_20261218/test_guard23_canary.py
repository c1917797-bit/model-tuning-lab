"""Offline synthetic mechanism checks. No cards, model, or live performance claims."""
import json
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import guard23_canary as c
import test_guard23_deploy as fixtures


class GuardCanary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        f=fixtures.GuardDeployment()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.path=f.output
        self.v=c.load(self.path,c.MANIFEST,c.MODULE)
        self.cli=[sys.executable,"-B",c.__file__,"plan","--deploy",str(self.path),
                  "--manifest-sha256",c.MANIFEST,"--module-sha256",c.MODULE]

    def exercise(self,verify=False):
        mock=NS(is_current_stream_capturing=lambda:False)
        with patch.object(torch,"npu",mock,create=True),torch.inference_mode():
            return c.exercise(self.v,torch,torch.device("cpu"),verify)

    def test_plan_is_read_only_without_device_or_pass(self):
        before={file.name:file.read_bytes() for file in self.path.iterdir() if file.is_file()}
        result=json.loads(subprocess.check_output(self.cli))
        self.assertEqual(result["order"],[[20,896,0,20],[18,896,0,18],[20,896,0,20]])
        for name in ("mock_receivers","mock_scheduler","synthetic_inputs","mock_gdn"):
            self.assertIs(result[name],True)
        for name in ("device_execution","formal","model_loaded","live_model_numerical_pass","performance"):
            self.assertIs(result[name],False)
        self.assertNotIn("mechanism_passed",result)
        self.assertEqual(before,{file.name:file.read_bytes() for file in self.path.iterdir() if file.is_file()})
        self.assertFalse((self.path/"__pycache__").exists())

    def test_cli_and_mapping_reject_out_of_scope(self):
        self.cli[3]="run"
        out=subprocess.run(self.cli,capture_output=True)
        self.assertNotEqual(out.returncode,0)
        self.assertIn(b"--physical",out.stderr)
        self.assertFalse(out.stdout)
        with self.assertRaisesRegex(ValueError,"invalid physical"):
            c.launch(self.v,7)
        with patch.dict(sys.modules,{"torch_npu":NS()}),patch.object(
                torch,"npu",NS(device_count=lambda:2),create=True):
            with self.assertRaisesRegex(ValueError,"single visible"):
                c.launch(self.v,2)
        with patch.dict(sys.modules,{"torch_npu":NS()}),patch.object(
                torch,"npu",NS(device_count=lambda:1,current_device=lambda:0),create=True),patch.object(
                c.ctypes,"CDLL",return_value=NS(aclrtGetPhyDevIdByLogicDevId=lambda *_:1)):
            with self.assertRaisesRegex(ValueError,"wrong NPU mapping"):
                c.launch(self.v,2)

    def test_tamper_and_unknown_pins_fail(self):
        for manifest,module in ((c.MANIFEST,"0"*64),("f"*64,c.MODULE)):
            with self.assertRaisesRegex(ValueError,"unrecognized deployment"):
                c.load(self.path,manifest,module)
        for name in ("LEAN_VARIANT.json","tw_live.py","vtc22.py"):
            target=self.path/name
            original=target.read_bytes()
            target.write_bytes(original+b"\n")
            with self.assertRaisesRegex(ValueError,"input drift"):
                c.load(self.path,c.MANIFEST,c.MODULE)
            target.write_bytes(original)

    def test_allow_reject_allow_reuse_is_safe(self):
        for verify in (True,False):
            rows=self.exercise(verify)
            self.assertEqual([r["direct"] for r in rows],[48,0,48])
            self.assertEqual([r["fallback"] for r in rows],[{},{"unverified_shape":48},{}])
            self.assertEqual([r["guard_checks"] for r in rows],[48,0,48] if verify else [0]*3)
            for r in rows:
                self.assertEqual((r["independent_checks"],r["padding_rows"],r["readbacks"]),(48,7,1))

    def test_bad_whitelist_cannot_pass(self):
        frozen=self.v._VTC22_FULL48
        for wrong in (frozen|{c.DENY},frozen-{c.ACCEPT}):
            with patch.object(self.v,"_VTC22_FULL48",wrong):
                with self.assertRaisesRegex(ValueError,"guard decision"):
                    self.exercise()

    def test_measure_mode_still_catches_bad_padding_or_payload(self):
        place=self.v.Merge.place
        for index in (-1,0):
            def bad(move,out,*args):
                place(move,out,*args)
                out[index].fill_(127)
            with patch.object(self.v.Merge,"place",bad):
                with self.assertRaisesRegex(ValueError,"output or padding"):
                    self.exercise()

    def test_input_corruption_detected(self):
        place=self.v.Merge.place
        def corrupt(move,out,spec,other):
            place(move,out,spec,other)
            if len(move.frame["calls"])==48:
                spec.zero_()
        with patch.object(self.v.Merge,"place",corrupt):
            with self.assertRaisesRegex(ValueError,"mutated input"):
                self.exercise()


if __name__=="__main__":
    unittest.main()
