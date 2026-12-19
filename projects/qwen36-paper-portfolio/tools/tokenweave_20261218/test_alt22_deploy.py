"""Offline only. Original four-file entry, verification and lifetime checks."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

import alt22_deploy as gen
import alt_deploy
import lean_depth
import lean_variant
import q64_budget21 as budget
from test_gdn21 import load,emit
from test_lean_variant import STUB
import test_live
from test_q64_budget21 import CAP_DIR
from test_weave import inputs, Event, check_bits
import tri21_deploy


# Keep the original staging, worker registration, mode and startup guard.
# Only this isolated registration test stubs out computation. The 63-layer
# test below runs the deployed compute, actual verifier and ALT markers.
WORKERS = STUB.replace("        self.flags = [True]*189",
    "        self.flags = [True]*189\n        self.inputs = [[True]*3 for _ in range(63)]").replace(
    "stack=lambda flags:NS(tolist=lambda:flags),",
    "cat=lambda parts:NS(tolist=lambda:sum(parts,[])),stack=lambda flags:NS(tolist=lambda:flags),")


class Deployment(unittest.TestCase):
    def setUp(self):
        for p in (patch.object(sys,"dont_write_bytecode",True),patch.dict(os.environ),
                  patch.dict(sys.modules)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("Q38_TW_RESTORE",None)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        depth,alt,self.src,self.dest = [self.root/n for n in ("depth","alt","tri","pieces")]
        files = lean_depth.render(gen.HERE,gen.HERE/"tw_lean.py",6,6)
        lean_variant.materialize(depth,files,True)
        alt_deploy.deploy(depth,alt,True)
        tri21_deploy.deploy(alt,self.src,True)
        self.doc = gen.deploy(self.src,self.dest,True)

    def test_inventory_and_q64_budget(self):
        self.assertEqual(self.doc,gen.deploy(self.src,self.dest,False))
        self.assertEqual(self.doc["files"]["tw_lean.py"],gen.CANDIDATE)
        changed = {n for n in self.doc["files"] if gen.read(self.dest/n)!=gen.read(self.src/n)}
        self.assertEqual(changed,{"tw_live.py","tw_lean.py"})
        _,_,identity = budget.payload(self.dest,self.doc["manifest_sha256"],CAP_DIR)
        self.assertEqual(identity["auditor_sha256"],self.doc["files"]["q64_audit.py"])
        self.assertEqual(identity["collect_seconds"],2250)
        self.assertEqual(identity["stage_seconds"],2850)
        for mode in ("measure","verify"):
            entry, = json.loads(gen.read(self.dest/(mode+".json")))["plugins"]
            self.assertEqual(entry["files"],lean_variant.FILES)
        with self.assertRaises(FileExistsError):
            gen.deploy(self.src,self.dest,True)
        with self.assertRaises(ValueError):
            gen.render(self.root/"alt")
        with self.assertRaises(ValueError):
            budget.payload(self.dest,gen.PARENT,CAP_DIR)
        (self.dest/"tw_live.py").write_bytes(gen.read(self.src/"tw_live.py"))
        with self.assertRaisesRegex(ValueError,"drift"):
            gen.deploy(self.src,self.dest,False)

    def test_both_auditors_and_additional_proof(self):
        a,b = [load(self.dest,k) for k in ("audit_live","q64_audit")]
        for mode in ("measure","verify"):
            owner = self.root/mode
            root = owner/"candidate"
            root.mkdir(parents=True)
            proc = subprocess.run([sys.executable,"-B","-c",WORKERS,mode,"select","6",str(root)],
                                   cwd=self.dest,text=True,capture_output=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            emit(owner/"exit_code",[0])
            emit(root/"cleanup.json",[dict(server_exit=0)])
            (root/"server.stdout").write_text("".join(
                f"Iteration({i}): 1 context requests, 7182 context tokens, 1 generation requests, "
                "2 generation tokens, iteration elapsed time: 12.2 ms\n" for i in range(1,71)))
            (root/"server.stderr").write_text("")
            pins = json.loads((root/"ENTRY_PLAN.json").read_bytes())["plugin_hashes"]
            general = dict(plugins=["q38_weave"],graph_logs_present=True,
                           formal_comparison=False,measured_exact=19)
            total = 4*70*189 if mode=="verify" else 0
            self.assertEqual(a.inspect(owner,general)["boundary_checks"],total)
            self.assertEqual(b.inspect_workers(root,pins,[7184]*70,mode)["same_input_boundary_checks"],total)
            trace = root/"q38_weave"/"rank-0.jsonl"
            lines = [json.loads(v) for v in trace.read_bytes().splitlines()]
            if mode=="measure":
                self.assertNotIn("input_checks",lines[1])
                with self.assertRaises(ValueError):
                    gen.proof(owner,self.dest,self.doc)
                continue
            receipt = gen.proof(owner,self.dest,self.doc)
            self.assertEqual(receipt["actual_input_checks"],total)
            self.assertEqual(receipt["boundary_checks"],total)
            for key,wrong in (("input_checks",188),("input_failed",[1]),("failed",[5]),("k",3600)):
                before = lines[1][key]
                lines[1][key] = wrong
                emit(trace,lines)
                with self.assertRaises(ValueError):
                    gen.proof(owner,self.dest,self.doc)
                lines[1][key] = before

    def test_worker_stops_on_input_failure_alone(self):
        bad = WORKERS.replace("[[True]*3 for _ in range(63)]","[[False,True,True] for _ in range(63)]")
        root = self.root/"failed"
        root.mkdir()
        proc = subprocess.run([sys.executable,"-B","-c",bad,"verify","select","6",str(root)],
                               cwd=self.dest,text=True,capture_output=True)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn("boundary mismatch",proc.stderr)
        rows = (root/"q38_weave"/"rank-0.jsonl").read_bytes().splitlines()
        failed = json.loads(rows[1])
        self.assertEqual(failed["failed"],[])
        self.assertEqual(failed["input_failed"],list(range(0,189,3)))

    def test_actual_handoff_and_corruption_between_layers(self):
        for mod in ("tw_stream","tw_capture","tw_lean"):
            sys.modules[mod] = load(self.dest,mod)
        live = load(self.dest,"tw_live")
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(1)
        for verify,n,fault in ((True,7184,None),(False,7722,None),
                               (True,80,"post_producer"),(True,80,"copied_input")):
            k = 24 if n==80 else ((n+576)//1152)*384
            order = live.flow.indices(torch,"cpu",n,k)
            d = inputs(n)
            layers = [dict(d,wo=d["wo"].clone()) for _ in range(63)]
            mapping = {x["wo"].data_ptr():(i,d["wup"].data_ptr(),d["wd"].data_ptr(),d["wq"])
                       for i,x in enumerate(layers)}
            cpu,orig,fn = test_live.fixture(d,verify)
            cpu.torch.stack = torch.stack
            graph = test_live.Graph(fn)
            block = live.Block(cpu.torch,orig.group,mapping,n,order,k,cpu.comm,verify)
            original = live.flow.compute
            previous = d["res"]
            def submit(t,data,ar,norm,*rest):
                nonlocal previous
                self.assertIs(data["res"],previous)
                if block.layer==19 and fault=="post_producer":
                    # Producer has passed its verification. Mutate the
                    # second physical input on its own stream before use.
                    self.assertTrue(all(block.flags))
                    with cpu.stream(cpu.comm):
                        previous.chunks[1].view(torch.int16)[0,1] ^= 1
                def use(y,r,w):
                    if block.layer==19 and fault=="copied_input" and w is data["w1"]:
                        r = r.clone()
                    return norm(y,r,w)
                result = original(t,data,ar,use,*rest)
                previous = result["res2"]
                return result
            residual = d["res"]
            for layer in layers:
                cpu.d = layer
                expected = fn(dict(layer,res=residual))
                residual = expected["res2"]
            def forward():
                r = d["res"]
                for layer in layers:
                    cpu.d = layer
                    output = graph.fx_run_eagerly(dict(layer,res=r))
                    r = output["res2"]
                return output
            waits = []
            with patch.object(live.flow,"compute",submit), \
                 patch.object(Event,"synchronize",lambda ev:waits.append(ev),create=True):
                if fault=="copied_input":
                    with self.assertRaisesRegex(RuntimeError,"input identity"):
                        block.run(test_live.Graph,forward)
                    self.assertIs(cpu.active,cpu.main)
                    self.assertEqual(cpu.comm.waits[-1],cpu.main.clock)
                    continue
                got = block.run(test_live.Graph,forward)
            self.assertEqual((block.alt_links,block.pending_alt),(62,None))
            self.assertEqual(len(waits),0 if verify else 61)
            self.assertEqual(len(block.flags),189 if verify else 0)
            self.assertEqual(len(block.inputs),63 if verify else 0)
            if fault=="post_producer":
                self.assertEqual(torch.cat(block.inputs).tolist().index(False),19*3+1)
                continue
            if verify:
                self.assertEqual(torch.cat(block.inputs).tolist(),[True]*189)
                self.assertTrue(all(block.flags))
            check_bits(self,got,expected)


if __name__=="__main__":
    unittest.main()
