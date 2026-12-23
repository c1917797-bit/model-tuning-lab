"""Offline checks for S117 and S119. No NPU or service access."""
import inspect
import os
import unittest
from unittest.mock import patch

import torch

import lane119
import trial117
import test_lane88 as fixture


class TestProjection(unittest.TestCase):
    setUpClass = classmethod(fixture.Lane.setUpClass.__func__)
    setUp = fixture.Lane.setUp
    prep = fixture.Lane.prep

    def engine(self, s):
        lib = s.engine()
        lib.weights = lambda n: ("wo", "wup", "wq") if n == 5 else s.j.select37.weights(n)
        names = lib.choices("goz", s.MODE)
        spec = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), names, 5)
        table = {str(step): [spec]*4 for step, _, _ in self.geom}
        return lib, lib.configure(self.prev, self.geom, table, names, None)

    def test_stripes(self):
        # The fixture has 4-wide inputs instead of 5120. Change the
        # dimensions in the packing assertion only inside this simulation.
        ns = dict(vars(trial117))
        exec(inspect.getsource(trial117.pack).replace("[4352,5120]", "[4,4]"), ns)
        with patch.object(trial117, "pack", ns["pack"]):
            lib, cfg = self.engine(trial117)
        for step, _, n in self.geom:
            args = self.prep(n)
            row = lib.kernels(cfg, self.geom, step, 0, {})[0](*args)
            self.assertEqual(row["full"], {"C": [], "Z": []})
            self.assertTrue(row["complete"])
            pieces = [1152,3072,n-4224]
            for op in ("gate0","gate1","wd"):
                self.assertEqual([x for k,x in row["calls"]["Z"] if k==op], pieces)
            self.assertEqual([x for k,x in row["calls"]["Z"] if k=="ar"], pieces*2)

    def test_guard(self):
        with self.assertRaises(RuntimeError):
            trial117.schedule({"policy":"other"})

    def test_private_communication(self):
        lib, cfg = self.engine(lane119)
        args, state = fixture.Lane.inputs(self)
        t, dist, d, stream, norm = args
        def reduce(x, group=None):
            if x.dtype == torch.int32:
                if group is not None:
                    x.fill_(10)
                else:
                    x.mul_(4)
                return
            self.assertIs(t.npu.active,stream)
            state.sums.append(group is state.aux)
            t.npu.op("ar", x, 4)
            x.mul_(2)
        dist.all_reduce = reduce
        info = {}
        with patch.dict(os.environ,HCCL_OP_EXPANSION_MODE=""):
            row = lib.kernels(cfg,self.geom,17,0,info)[0](*args)
        self.assertEqual(row["full"],{"C":[],"Z":[]})
        self.assertEqual(row["calls"]["Z"],row["calls"]["C"])
        self.assertEqual(state.sums,[False]*6+[True]*6)
        self.assertEqual(dist.new_group.call_args.kwargs["pg_options"].hccl_config,
                         {"hccl_op_expansion_mode":3})
        proof = info["lane119"]
        self.assertFalse(proof["resources"]["engine_confirmed"])
        proof["counts"][0] -= 1
        with self.assertRaises(RuntimeError):
            lane119.audit_lane(proof,0,row["phase"])


if __name__ == "__main__":
    unittest.main()
