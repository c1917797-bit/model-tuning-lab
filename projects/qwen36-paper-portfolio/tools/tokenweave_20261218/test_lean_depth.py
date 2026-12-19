"""CPU-only tests for the generated depth-two select launcher."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import lean_depth as depth
import lean_variant
import test_live
from test_weave import check_bits, inputs, Event


def without_measure_fences(source):
    """Drop exactly two measure-only branches and compare every other AST node."""
    tree = ast.parse(source)
    block, = [x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="Block"]
    norm, = [x for x in block.body if isinstance(x,ast.FunctionDef) and x.name=="norm"]
    submit, = [i for i,x in enumerate(norm.body) if isinstance(x,ast.Assign)
               and isinstance(x.value,ast.Call) and ast.unparse(x.value.func)=="flow.compute"]
    for i in (submit+1,submit-1):
        guard = norm.body.pop(i)
        if not (isinstance(guard,ast.If) and not guard.orelse and
                isinstance(guard.test,ast.BoolOp) and isinstance(guard.test.op,ast.And) and
                ast.unparse(guard.test.values[0])=="not self.verify"):
            raise AssertionError("expected only measure-only fences around compute")
    return ast.dump(tree)


def plugin(files):
    with patch.dict(os.environ,{},clear=False), patch.dict(sys.modules):
        os.environ.pop("Q38_TW_RESTORE",None)
        for name in ("tw_stream","tw_capture","tw_lean","tw_live"):
            mod = ModuleType(name)
            sys.modules[name] = mod
            filename = name+".py"
            exec(compile(files[filename],filename,"exec"),mod.__dict__)
        return mod


class Depth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base,lean = depth.HERE,depth.HERE/"tw_lean.py"
        cls.original = lean_variant.render(base,lean,"select",1,16)
        cls.files = depth.render(base,lean,1,16)
        cls.live = plugin(cls.files)

    def test_only_host_fences_changed(self):
        changed = {k for k in self.original if self.original[k] != self.files[k]}
        self.assertEqual(changed,{"tw_live.py",depth.MANIFEST})
        self.assertEqual(set(self.original),set(self.files))
        self.assertEqual(without_measure_fences(self.original["tw_live.py"]),
                         without_measure_fences(self.files["tw_live.py"]))
        manifest = json.loads(self.files[depth.MANIFEST])
        self.assertEqual(manifest["measure_host_depth"],2)
        self.assertEqual(manifest["restore"],"select")
        self.assertEqual(manifest["parent_generator_sha256"],depth.PARENT_SHA)
        self.assertEqual(manifest["parent_manifest_sha256"],depth.sha(self.original[depth.MANIFEST]))
        self.assertEqual(manifest["parent_tw_live_sha256"],depth.sha(self.original["tw_live.py"]))
        self.assertEqual(manifest["files"],{k:depth.sha(v) for k,v in self.files.items()
                                            if k!=depth.MANIFEST})

    def test_cli_and_drift_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder/"variant"
            def invoke(verb,*extra):
                return subprocess.run([sys.executable,"-B",str(depth.HERE/"lean_depth.py"),
                                       verb,"--out",str(out),"--buffers","1","--verify-buffers","13",
                                       *extra],cwd=folder,text=True,capture_output=True)
            for args in (("--buffers","0"),("--verify-buffers","0"),("--restore","copy")):
                self.assertNotEqual(invoke("build",*args).returncode,0)
                self.assertFalse(out.exists())
            built = invoke("build")
            self.assertEqual(built.returncode,0,built.stderr)
            manifest = json.loads(built.stdout)
            self.assertEqual((manifest["verify_buffers"],manifest["measure_buffers"]),(13,1))
            self.assertEqual(manifest["generator_sha256"],
                             depth.sha(Path(depth.__file__).read_bytes().replace(b"\r\n",b"\n")))
            checked = invoke("check","--restore","select")
            self.assertEqual(checked.returncode,0,checked.stderr)
            self.assertEqual(checked.stdout,built.stdout)
            self.assertNotEqual(invoke("build").returncode,0)
            self.assertNotEqual(invoke("check","--buffers","2").returncode,0)
            (out/"tw_live.py").write_bytes(self.original["tw_live.py"])
            self.assertNotEqual(invoke("check").returncode,0)
            (folder/"lean_variant.py").write_text("raise AssertionError('must never execute')")
            with patch.object(depth,"HERE",folder),self.assertRaisesRegex(ValueError,"generator drift"):
                depth.parent()

    def frame(self, live, verify, stream=True, fail=False):
        d = inputs(80)
        with patch.object(test_live,"live",live):
            cpu,block,fn = test_live.fixture(d,verify)
        if not stream:
            block.stream = None
        ref = fn(d)
        cpu.calls.clear()
        graph = test_live.Graph(fn)
        old = test_live.Graph.fx_run_eagerly
        timeline = []
        markers = []
        syncs = []
        compute = live.flow.compute
        def submit(*a,**kw):
            timeline.append(("submit",block.layer))
            return compute(*a,**kw)
        def host_wait(marker):
            self.assertIs(marker.sender,cpu.main)
            timeline.append(("wait",markers.index(marker)))
            if fail:
                raise RuntimeError("wait failed")
        def run():
            for i in range(63):
                local = dict(d,wo=d["wo"].clone())
                cpu.d = local
                block.mapping[local["wo"].data_ptr()] = (
                    i,d["wup"].data_ptr(),d["wd"].data_ptr(),d["wq"])
                got = graph.fx_run_eagerly(local)
                check_bits(self,got,ref)
                if verify or not stream:
                    self.assertFalse(hasattr(block,"pending_outputs"))
                elif hasattr(block,"pending_outputs"):
                    markers.append(block.pending_outputs[-1])
                    self.assertEqual(block.pending_outputs,markers[-2:])
                else:
                    markers.append(block.previous_output)
        cpu.synchronize = lambda:syncs.append(block.layer)
        with patch.object(Event,"synchronize",host_wait,create=True),patch.object(live.flow,"compute",submit):
            if fail:
                with self.assertRaisesRegex(RuntimeError,"wait failed"):
                    block.run(test_live.Graph,run)
                self.assertEqual(timeline,[("submit",0),("submit",1),("wait",0)])
                self.assertIs(test_live.Graph.fx_run_eagerly,old)
                return
            block.run(test_live.Graph,run)
        self.assertIs(test_live.Graph.fx_run_eagerly,old)
        self.assertEqual(block.done,list(range(63)))
        self.assertEqual([bool(x) for x in block.flags],[True]*189 if verify else [])
        self.assertEqual(syncs,list(range(63)) if verify else [])
        self.assertEqual(len(set(markers)),0 if verify or not stream else 63)
        return timeline,[(op,q==cpu.main,n) for op,q,n in cpu.calls]

    def test_depth_and_device_dag_across_forwards(self):
        control,ops = self.frame(plugin(self.original),False)
        self.assertEqual([i for kind,i in control if kind=="wait"],list(range(62)))
        expected = []
        for i in range(63):
            if i>=2:
                expected.append(("wait",i-2))
            expected.append(("submit",i))
        for _ in range(2):
            timeline,actual = self.frame(self.live,False)
            self.assertEqual(timeline,expected)
            self.assertEqual(actual,ops)

    def test_verify_and_streamless_use_no_queue(self):
        for verify,stream in ((True,True),(False,False)):
            timeline,_ = self.frame(self.live,verify,stream)
            self.assertEqual(timeline,[("submit",i) for i in range(63)])

    def test_wait_failure_stops_before_new_collectives(self):
        self.frame(self.live,False,fail=True)

    def test_native_q_one_bit_error_still_fails(self):
        with patch.object(test_live,"live",self.live):
            case = test_live.Live("test_verifier_detects_native_only_wq_bit_flip")
            case.debug()


if __name__=="__main__":
    unittest.main()
