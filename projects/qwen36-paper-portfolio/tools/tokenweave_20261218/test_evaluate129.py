"""CPU-only contracts for the two S129 CRC cases. No captured tensors required."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

import evaluate83 as old
import evaluate129 as ev


class Standalone(unittest.TestCase):
    def config(self):
        return ev.campaign([ev.case(*s,130.) for s in ev.CASES])

    def test_campaign(self):
        cfg=self.config()
        self.assertEqual(cfg["evaluation_backend"],"standalone")
        self.assertEqual(cfg["dsl"],"triton")
        self.assertEqual(cfg["adapter_sha256"],sha256(Path(ev.__file__).read_bytes()).hexdigest())
        self.assertEqual(cfg["operator"],"S129Linear")
        gate,down=cfg["cases"]
        self.assertEqual(gate["case_id"],"s17-p0-gateup")
        self.assertEqual(down["case_id"],"s17-p0-down")
        self.assertEqual(gate["input_shape"],[[2304,5120],[8704,5120]])
        self.assertEqual(down["input_shape"],[[2304,4352],[5120,4352]])
        self.assertTrue(all(c["dtype"]==["bfloat16"]*2 and c["target_us"]==100.
                            and c["attrs"]["transpose_b"] for c in cfg["cases"]))
        for bad in (False,0.,-1.,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                ev.case(*ev.CASES[0],bad)
        with self.assertRaises(ValueError):
            ev.case("gateup",2304,4352,5120,130.)

    def test_frame_and_gather(self):
        self.assertEqual(ev.FRAME,old.FRAMES[0][-1])
        self.assertEqual(ev.rows(),old.layout(7184)[0])
        self.assertEqual(ev.rows()[:3],[0,1,2])
        self.assertEqual(ev.rows()[192],599)
        self.assertEqual(len(set(ev.rows())),2304)
        self.assertEqual(ev.SHAPES["wd"],(5120,4352))
        self.assertEqual(ev.SHAPES["act"],(7184,4352))
        self.assertEqual(ev.SHAPES["down"],(7184,5120))
        with patch.object(ev,"ORDER","0"*64),self.assertRaises(ValueError):
            ev.rows()

    def test_calibration_and_mapping(self):
        cfg=self.config()
        campaign=Mock()
        args=NS(stage="calibrate",campaign=campaign,report=Path("never-created"))
        with patch.object(Path,"is_file",return_value=True), \
             patch.object(Path,"is_symlink",return_value=False), \
             patch.object(Path,"read_bytes",return_value=b"native") as read:
            self.assertTrue(ev.source(args)[-1])
            read.side_effect=[b"candidate",b"native"]
            with self.assertRaisesRegex(ValueError,"native calibration"):
                ev.source(args)
            args.stage="evaluate"
            read.side_effect=[b"candidate",b"native"]*2
            campaign.read_bytes.return_value=json.dumps(cfg).encode()
            self.assertFalse(ev.source(args)[-1])
            cfg["cases"].reverse()
            campaign.read_bytes.return_value=json.dumps(cfg).encode()
            with self.assertRaisesRegex(ValueError,"campaign cases"):
                ev.source(args)

    def test_timer(self):
        t=Mock()
        t.npu.Event.return_value.elapsed_time.return_value=2.
        op=Mock(side_effect=range(39))
        with patch.object(ev.time,"perf_counter_ns",side_effect=range(0,36000000,2000000)):
            last,device,wall=ev.sample(t,op)
        self.assertEqual((last,op.call_count),(38,39))
        self.assertEqual(device,[500.]*9)
        self.assertEqual(wall,[500.]*9)
        self.assertEqual(t.npu.synchronize.call_count,9)
        for bad in (0,-1,float("nan")):
            t.npu.Event.return_value.elapsed_time.return_value=bad
            with self.assertRaisesRegex(ValueError,"timer"):
                ev.sample(t,lambda:None)

    def test_bitdiff(self):
        x=torch.tensor([[0.,2.]],dtype=torch.bfloat16)
        y=torch.tensor([[-0.,2.]],dtype=torch.bfloat16)
        self.assertEqual(ev.bitdiff(torch,x,x),0)
        self.assertEqual(ev.bitdiff(torch,x,y),1)
        for bad in (y.float(),y.t(),y*float("inf")):
            with self.assertRaises(ValueError):
                ev.bitdiff(torch,bad,x)


class Operands(unittest.TestCase):
    def setUp(self):
        x=torch.arange(12,dtype=torch.bfloat16).reshape(3,4)
        w=torch.eye(4,dtype=torch.bfloat16)
        wd=torch.ones(4,2,dtype=torch.bfloat16)
        # A stand-in tests routing, not NPU numerical equivalence.
        self.swiglu=Mock(side_effect=lambda z:z[:,:2]*z[:,2:])
        act=self.swiglu(x)
        self.swiglu.reset_mock()
        self.data=dict(norm1=x,wup=w,up=x.clone(),act=act,wd=wd,
                       down=torch.nn.functional.linear(act,wd))
        def pack(value,fmt):
            z=value.clone()
            z.layout129=fmt
            return z
        self.tn=NS(npu_format_cast=pack,get_npu_format=lambda v:getattr(v,"layout129",2))
        self.native=Mock(side_effect=torch.nn.functional.linear)
        self.t=NS(nn=NS(functional=NS(linear=self.native)),bfloat16=torch.bfloat16,
                  ops=NS(npu=NS(npu_swiglu=self.swiglu)))

    def measure(self,which,fn,baseline=False):
        spec=("gateup",3,4,4) if which=="gateup" else ("down",3,2,4)
        def timer(t,call):
            return call(),[9.]*9,[10.]*9
        with patch.object(torch.Tensor,"npu",lambda x:x.clone(),create=True), \
             patch.object(ev,"sample",timer), \
             patch.object(ev,"compare",lambda t,x,y:ev.bitdiff(torch,x,y)):
            return ev.measure(self.t,self.tn,self.data,spec,fn,baseline)

    def test_native_nz_candidate_nd(self):
        for native in (True,False):
            kernel=Mock(side_effect=torch.nn.functional.linear)
            result=self.measure("gateup",kernel,native)
            self.assertTrue(result["passed"])
            self.assertEqual(result["nz"],native)
            self.assertEqual(self.tn.get_npu_format(self.native.call_args.args[1]),29)
            self.assertEqual(kernel.call_count,2)
            for args,kwargs in kernel.call_args_list:
                self.assertEqual((len(args),kwargs),(2,{}))
                self.assertEqual(self.tn.get_npu_format(args[1]),29 if native else 2)
        self.assertEqual(self.swiglu.call_count,6)

    def test_down_independent(self):
        # Altering either GateUp input cannot change the measured Down operands.
        self.data["norm1"].zero_()
        self.data["wup"].zero_()
        for native in (True,False):
            kernel=Mock(side_effect=torch.nn.functional.linear)
            result=self.measure("down",kernel,native)
            self.assertTrue(result["passed"])
            self.assertFalse(result["nz"])
            self.assertIsNone(result["activation_witness_mismatch"])
            for args,kwargs in kernel.call_args_list:
                self.assertEqual((len(args),kwargs),(2,{}))
                self.assertTrue(torch.equal(args[0],self.data["act"]))
                self.assertEqual(self.tn.get_npu_format(args[1]),2)
                self.assertEqual(self.tn.get_npu_format(self.native.call_args.args[1]),2)
        self.swiglu.assert_not_called()

    def test_gate_error_hidden_by_activation(self):
        # At row 0 gate[0] is zero, so changing up[0] can leave SwiGLU unchanged.
        def kernel(x,w):
            out=torch.nn.functional.linear(x,w)
            out[0,2]+=1
            return out
        result=self.measure("gateup",kernel)
        self.assertFalse(result["passed"])
        self.assertEqual(result["output_mismatch"],1)
        self.assertEqual(result["activation_output_mismatch"],0)

    def test_mutation_and_bad_reference(self):
        def kernel(x,w):
            out=torch.nn.functional.linear(x,w)
            w.zero_()
            return out
        with self.assertRaisesRegex(ValueError,"mutation"):
            self.measure("down",kernel)
        self.data["down"][0,0]+=1
        with self.assertRaisesRegex(ValueError,"native differs"):
            self.measure("down",kernel)


if __name__=="__main__":
    unittest.main()
