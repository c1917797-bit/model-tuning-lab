"""CPU deployment, 63-layer BF16 handoff and Q32/Q64 audit contracts."""
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

import test_gdn21 as gdn
from test_gdn21 import load, emit
from test_lean_variant import STUB
import test_live
from test_weave import inputs, Event, check_bits
import tri21_deploy as gen
import tri21_flow as flow


PINS = ("5a09b4ec6b2abe04f1addeb5686308a9ad4c10c3f3391a5baafa4fb2a044901d",
        "00395d296755c56f2620030506e4352d3562c5f0637bbbf8a809238222988372")
GENERAL = dict(plugins=["q38_weave"],graph_logs_present=True,
               formal_comparison=False,measured_exact=19)


class Deployment(unittest.TestCase):
    def setUp(self):
        for p in (patch.object(sys,"dont_write_bytecode",True),patch.dict(os.environ)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("Q38_TW_RESTORE",None)
        gdn.Deployment.setUp(self)
        self.combo = self.new
        self.plain = self.root/"tri"
        self.new = self.root/"tri-gdn"
        for enabled,parent,target in self.cases():
            doc = gen.deploy(parent,target,True,enabled)
            self.assertEqual(doc["manifest_sha256"],PINS[enabled])
            if enabled:
                self.pins = {k:doc["files"][k] for k in gdn.gen.SITE}
                for key in ("gdn21_original","gdn_prefill_probe","gdn21_audit"):
                    sys.modules[key] = load(target,key)
                self.audit = sys.modules["gdn21_audit"]

    def cases(self):
        return [(False,self.alt,self.plain),(True,self.combo,self.new)]

    def test_roundtrip_and_pins(self):
        for enabled,parent,target in self.cases():
            doc = gen.deploy(parent,target,False,enabled)
            self.assertEqual(doc["tri21_gdn"],enabled)
            self.assertEqual(doc["files"]["tw_lean.py"],gen.CANDIDATE)
            self.assertEqual(doc["tri21_original_core"],flow.INPUT_SHA)
            self.assertEqual(doc["tri21_piece_rows"],["k","k","n-2*k"])
            self.assertEqual((doc["measure_host_depth"],doc["internal_residual_edges"],
                              doc["verify_buffers"],doc["measure_buffers"]),(2,62,6,6))
            changed = {n for n in doc["files"] if gen.read(parent/n)!=gen.read(target/n)}
            self.assertEqual(changed,{"tw_lean.py","tw_live.py","audit_live.py","q64_audit.py"})
            for name in changed-{"tw_lean.py"}:
                self.assertEqual(gen.read(target/name).replace(doc["tri21_k"].encode(),
                                 b"((n+23)//24)*12"),gen.read(parent/name))
            for mode in ("measure","verify"):
                entry, = json.loads(gen.read(target/(mode+".json")))["plugins"]
                self.assertEqual(entry["files"],gdn.gen.SITE if enabled else gdn.gen.TW)
            with self.assertRaises(FileExistsError):
                gen.deploy(parent,target,True,enabled)
            with self.assertRaises(ValueError):
                gen.render(parent,not enabled)
            (target/"audit_live.py").write_bytes(gen.read(parent/"audit_live.py"))
            with self.assertRaisesRegex(ValueError,"drift"):
                gen.deploy(parent,target,False,enabled)

    def test_worker_and_auditors(self):
        # Actual staging and registration, four simulated ranks. Exercise
        # both cut ranges, including the 7488 midpoint's tie-up policy.
        a32,a64 = [load(self.plain,k) for k in ("audit_live","q64_audit")]
        for n in (7486,7488):
            for mode in ("verify","measure"):
                stage = self.root/(mode+str(n))
                root = stage/"candidate"
                root.mkdir(parents=True)
                stub = STUB.replace("7184",str(n)).replace("7182",str(n-2))
                proc = subprocess.run([sys.executable,"-B","-c",stub,mode,"select","6",str(root)],
                                      cwd=self.plain,text=True,capture_output=True)
                self.assertEqual(proc.returncode,0,proc.stderr)
                emit(stage/"exit_code",[0])
                emit(root/"cleanup.json",[dict(server_exit=0)])
                (root/"server.stdout").write_text("".join(
                    f"Iteration({i}): 1 context requests, {n-2} context tokens, 1 generation requests, "
                    "2 generation tokens, iteration elapsed time: 12.2 ms\n" for i in range(1,71)))
                (root/"server.stderr").write_text("")
                pins = json.loads((root/"ENTRY_PLAN.json").read_bytes())["plugin_hashes"]
                expected = 4*70*189 if mode=="verify" else 0
                self.assertEqual(a32.inspect(stage,GENERAL)["boundary_checks"],expected)
                self.assertEqual(a64.inspect_workers(root,pins,[n]*70,mode)
                                 ["same_input_boundary_checks"],expected)
                trace = root/"q38_weave"/"rank-3.jsonl"
                rows = list(self.audit.rows(trace))
                self.assertEqual(rows[1]["k"],flow.width(n))
                rows[1]["k"] = ((n+23)//24)*12
                emit(trace,rows)
                with self.assertRaisesRegex(ValueError,"shape"):
                    a32.inspect(stage,GENERAL)
                with self.assertRaisesRegex(ValueError,"cut"):
                    a64.inspect_workers(root,pins,[n]*70,mode)

    def test_gdn_keeps_its_own_audit(self):
        for mode in ("verify","measure"):
            root = gdn.Deployment.stage(self,mode,70)
            emit(root.parent/"exit_code",[0])
            emit(root/"cleanup.json",[dict(server_exit=0)])
            emit(root/"ENTRY_PLAN.json",[dict(spec=self.audit.read(self.new/(mode+".json")),
                 simultaneous=True,plugin_hashes=self.pins,baseline="ppas-q32-A-probe02.zpMY6PPS")])
            for rank in range(4):
                trace = root/"q38_weave"/f"rank-{rank}.jsonl"
                rows = list(self.audit.rows(trace))
                for rec in rows[1:]:
                    rec["k"] = flow.width(rec["n"])
                emit(trace,rows)
            short = load(self.new,"audit_live").inspect(root.parent,GENERAL)
            long = load(self.new,"q64_audit").inspect_workers(root,self.pins,[7170]*71,mode)
            self.assertEqual(short["gdn21"],long["gdn21"])
            self.assertEqual(short["gdn21"]["manifest_sha256"],PINS[1])
            self.assertEqual(short["gdn21"]["calls_per_rank"],72*48)
            self.assertEqual(short["boundary_checks"],71*4*189 if mode=="verify" else 0)

    def test_63_layers_real_row_counts_reduced_width(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(1)
        for enabled,_,target in self.cases():
            for name in ("tw_stream","tw_capture","tw_lean"):
                sys.modules[name] = load(target,name)
            live = load(target,"tw_live")
            for verify,n in ((True,7184),(False,7722)):
                k = flow.width(n)
                order = live.flow.indices(torch,"cpu",n,k)
                d = inputs(n)
                layers = [dict(d,wo=d["wo"].clone()) for _ in range(63)]
                mapping = {x["wo"].data_ptr():(i,d["wup"].data_ptr(),d["wd"].data_ptr(),d["wq"])
                           for i,x in enumerate(layers)}
                cpu,base,fn = test_live.fixture(d,verify)
                graph = test_live.Graph(fn)
                block = live.Block(cpu.torch,base.group,mapping,n,order,k,cpu.comm,verify)
                original = live.flow.compute
                prev = d["res"]
                def submit(t,frame,*rest):
                    nonlocal prev
                    self.assertIs(frame["res"],prev)
                    self.assertEqual((frame["packed_in"],frame["packed_out"]),
                                     (block.layer>0,block.layer<62))
                    result = original(t,frame,*rest)
                    prev = result["res2"]
                    return result
                r = d["res"]
                for frame in layers:
                    cpu.d = frame
                    expected = fn(dict(frame,res=r))
                    r = expected["res2"]
                cpu.calls.clear()
                def forward():
                    value = d["res"]
                    for frame in layers:
                        cpu.d = frame
                        got = graph.fx_run_eagerly(dict(frame,res=value))
                        value = got["res2"]
                    return got
                waits = []
                with patch.object(live.flow,"compute",submit), \
                     patch.object(Event,"synchronize",lambda ev:waits.append(ev),create=True):
                    result = block.run(test_live.Graph,forward)
                check_bits(self,result,expected)
                self.assertEqual(block.done,list(range(63)))
                self.assertEqual((block.alt_links,block.pending_alt),(62,None))
                self.assertEqual([bool(x) for x in block.flags],[True]*189 if verify else [])
                self.assertEqual(len(waits),0 if verify else 61)
                self.assertEqual([m for name,_,m in cpu.calls if name=="wq" and m<n],
                                 [k,k,n-2*k]*63)


if __name__=="__main__":
    unittest.main()
