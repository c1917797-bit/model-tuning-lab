"""CPU-only unit tests for placement and the frozen performance path."""
from itertools import permutations
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import build371 as build

sys.path.insert(0,str(build.SOURCE / "src"))
from q38_weave import device
from q38_weave import vtc22


def simulated(rank=0,logical=0,count=4):
    return NS(npu=NS(current_device=lambda: logical, device_count=lambda: count),
              distributed=NS(get_rank=lambda: rank,get_world_size=lambda: 4)), NS(rank_in_group=rank,world_size=4)


class ACL:
    """Emulate the C ABI including out-of-band return status."""
    def __init__(self, mapping, rc=0):
        self.mapping = mapping
        self.rc = rc

    @property
    def aclrtGetPhyDevIdByLogicDevId(self):
        def physical(logical, out):
            out._obj.value = self.mapping[logical]
            return self.rc
        return physical


class DeviceTests(unittest.TestCase):
    def test_all_ordered_subsets_of_eight_ids(self):
        with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES":"7,6,5,4","ASCEND_VISIBLE_DEVICES":"3,5,7,9"}):
            with patch.object(device.ctypes,"CDLL") as lib:
                for mapping in permutations(range(8),4):
                    lib.return_value=ACL(mapping)
                    for rank in range(4):
                        logical=(rank+1)%4
                        got=device.binding(*simulated(rank,logical), NS(type="npu",index=logical))
                        self.assertEqual(got,(rank,logical,mapping[logical]))

    def test_one_visible_card_and_sparse_high_device(self):
        for rank,logical,count,physical in [(3,0,1,16),(2,6,8,11)]:
            with patch.object(device.ctypes,"CDLL",return_value=ACL({logical:physical})):
                self.assertEqual(device.binding(*simulated(rank,logical,count)),(rank,logical,physical))

    def test_missing_telemetry_never_guesses_or_selects_a_card(self):
        for library in (NS(), ACL([0],5), ACL([-1]), OSError("ACL unavailable")):
            kw={"side_effect":library} if isinstance(library,OSError) else {"return_value":library}
            with patch.object(device.ctypes,"CDLL",**kw), self.assertWarns(RuntimeWarning):
                self.assertEqual(device.binding(*simulated(2,0)),(2,0,None))

    def test_invalid_placement_never_probes_another_device(self):
        t,g=simulated(0,0)
        with patch.object(device,"physical") as query:
            for rank,logical,count in ((-1,0,4),(4,1,4),(0,-1,4),(0,4,4),(0,0,0),(0,True,4)):
                with self.assertRaises(RuntimeError):
                    device.binding(*simulated(rank,logical,count))
            for dev in [NS(type="cpu",index=0), NS(type="npu",index=2)]:
                with self.assertRaises(RuntimeError):
                    device.binding(t,g,dev)
            for attr,val in (("world_size",2),("rank_in_group",1)):
                with patch.object(g,attr,val), self.assertRaises(RuntimeError):
                    device.binding(t,g)
            query.assert_not_called()

    def test_no_new_compute_or_relaxed_source_gates(self):
        build.check_sources()
        import ast
        def tree(root, name):
            return ast.parse((root/"src/q38_weave"/name).read_bytes())
        for file,exclude in (("tw_live.py",{"install","_install_stream"}),
                             ("pack38.py",{"pack"}),("vtc22.py",{"physical_device","attach"})):
            def unchanged(root):
                return {node.name:ast.dump(node) for node in tree(root,file).body
                        if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name not in exclude}
            self.assertEqual(unchanged(build.SOURCE),unchanged(build.PARENT))
        assignment=next(a for a in tree(build.PARENT,"vtc22.py").body
                        if isinstance(a,ast.Assign) and getattr(a.targets[0],"id",None)=="PINS")
        self.assertEqual(vtc22.PINS,ast.literal_eval(assignment.value))


if __name__=="__main__":
    unittest.main()
