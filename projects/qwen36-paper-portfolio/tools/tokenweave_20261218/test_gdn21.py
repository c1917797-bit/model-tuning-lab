"""CPU contract tests only, including one fake MTP1 scheduler and one replayed prompt."""
from importlib.util import module_from_spec,spec_from_file_location
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import alt_deploy as alt
import gdn21_deploy as gen
import lean_depth
import lean_variant

GDN = gen.HERE.parent/"gdn_prefill_20261218"


def load(root,name):
    spec = spec_from_file_location(name,root/(name+".py"))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def emit(path,values):
    path.write_text("".join(json.dumps(x)+"\n" for x in values),encoding="utf-8")


class Deployment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        depth,self.alt,self.new = [self.root/name for name in ("d","a","b")]
        lean_variant.materialize(depth,lean_depth.render(alt.HERE,alt.HERE/"tw_lean.py",6,6),True)
        alt.deploy(depth,self.alt,True)
        self.receipt = gen.deploy(self.alt,self.new,GDN,True)
        self.pins = {k:self.receipt["files"][k] for k in gen.SITE}
        self.audit = load(self.new,"gdn21_audit")
        layout = load(self.new,"gdn_prefill_probe")
        self.native = dict(layout.PINS,norm=layout.PINS["norm"][0])
        modules = patch.dict(sys.modules,gdn21_audit=self.audit,gdn_prefill_probe=layout,
                             gdn21_original=load(self.new,"gdn21_original"))
        modules.start()
        self.addCleanup(modules.stop)

    def test_roundtrip(self):
        self.assertEqual(self.receipt,gen.deploy(self.alt,self.new,GDN,False))
        for name in ("mp_run.py","tw_stream.py","tw_lean.py","tw_capture.py","audit_mix.py"):
            self.assertEqual((self.new/name).read_bytes(),(self.alt/name).read_bytes())
        for mode in ("measure","verify"):
            entry, = self.audit.read(self.new/(mode+".json"))["plugins"]
            self.assertEqual(entry["files"],gen.SITE)
            self.assertEqual(entry["env"],{"Q38_WEAVE_MODE":mode,"Q38_WEAVE_DIR":"$TRACE"})
        with self.assertRaises(FileExistsError):
            gen.deploy(self.alt,self.new,GDN,True)
        (self.new/"gdn_candidate.py").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError,"output drift"):
            gen.deploy(self.alt,self.new,GDN,False)
        (self.alt/"tw_live.py").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError,"source drift"):
            gen.render(self.alt,GDN)

    def test_timing_no_retry_no_oracle(self):
        receipt = self.root/"hit.json"
        calls = []
        q,v,s = NS(shape=(1,7168,4,128)),NS(shape=(1,7168,12,128),dtype="bf16"),NS(shape=(2,),dtype="fp32")
        def native(*args):
            calls.append("native")
        def trial(*args):
            calls.append("trial")
            return v,s
        def run(sched):
            for _ in range(48):
                owner.fla_gdn_prefill(q,q,v,None,None,s,None,None,None)
        owner = type("Adapter",(),dict(fla_gdn_prefill=staticmethod(native)))
        runner = NS(execute_model=run)
        layout = NS(bypass_reason=lambda *x:None,head_first=trial)
        load(self.new,"gdn_candidate").install(runner,owner,None,None,layout,receipt,dict(rank=0))
        for cell in runner.execute_model.__closure__:
            if hasattr(cell.cell_contents,"close"):
                self.addCleanup(cell.cell_contents.close)
        def step(*counts):
            runner.execute_model(NS(num_scheduled_tokens=dict(enumerate(counts)),
                                    scheduled_spec_decode_tokens={i:[1] for i,n in enumerate(counts) if n==2}))
        step(1,2)
        step(7168)
        self.assertFalse(receipt.exists())
        step(7168,2)
        self.assertEqual(self.audit.read(receipt)["scheduled"],7170)
        self.assertEqual(calls,["native"]*48+["trial"]*96)
        def fail(*args):
            raise RuntimeError("no retry")
        layout.head_first = fail
        with self.assertRaisesRegex(RuntimeError,"no retry"):
            step(7168,2)
        frames = list(self.audit.rows(receipt.with_suffix(".jsonl")))
        self.assertEqual([x["taken"] for x in frames],[48,48])
        self.assertEqual([x["spec"] for x in frames],[0,1])
        self.assertEqual(len(calls),144)

    def test_worker_hook(self):
        sys.modules["tw_stream"] = load(self.new,"tw_stream")
        for name in ("tw_lean","tw_capture","gdn_candidate"):
            sys.modules[name] = load(self.new,name)
        sys.modules["vllm.distributed"] = NS(get_pcp_group=lambda:NS(world_size=1))
        live = load(self.new,"tw_live")
        calls = []
        sys.modules["gdn_prefill_probe"].attach = lambda *a:calls.append(a)
        sys.modules["gdn_candidate"].attach = lambda *a:calls.append(a)
        for verify in (True,False):
            root = self.root/("v" if verify else "m")
            klass = type("Worker",(),dict(load_model=lambda self:"loaded",model_runner="runner"))
            sys.modules["vllm_ascend.worker.worker"] = NS(NPUWorker=klass)
            with patch.dict(os.environ,{"Q38_WEAVE_DIR":str(root)},clear=True):
                live._gdn21(verify)
                with self.assertRaisesRegex(RuntimeError,"overlapping GDN"):
                    live._gdn21(verify)
                worker = klass()
                self.assertEqual(worker.load_model(),"loaded")
            args = ("runner","verify",root/"gdn21",1) if verify else (worker,root/"gdn21",None)
            self.assertEqual(calls.pop(),args)
            self.assertFalse(calls)

    def stage(self,mode,mixed=1):
        verify = mode=="verify"
        b = self.root/mode/"candidate"
        d = b/"q38_weave"/"gdn21"
        d.mkdir(parents=True)
        (b/"site").mkdir()
        for name in self.pins:
            (b/"site"/name).write_bytes((self.new/name).read_bytes())
        iters = [(1,8064,0,0),(0,0,1,2)]+[(1,7168,1,2)]*mixed+[(0,0,2,7170)]
        (b/"server.stdout").write_text("".join(
            f"Iteration({i}): {p} context requests, {c} context tokens, {s} generation requests, "
            f"{g} generation tokens, iteration elapsed time: 47 ms\n"
            for i,(p,c,s,g) in enumerate(iters,1)))
        (b/"server.stderr").write_bytes(b"")
        for r in range(4):
            ident = dict(rank=r,pid=87+r)
            head = dict(**ident,buffers=6,restore="select",verify=verify,physical=r+2,
                        source=self.pins["tw_live.py"],core=self.pins["tw_lean.py"],
                        capture=self.pins["tw_capture.py"],reference=self.pins["tw_stream.py"])
            tw = [head]
            for i in range(1,mixed+2 if verify else 2):
                tw.append(dict(step=i,n=7170,k=3588,calls=63,**(dict(checks=189,failed=[]) if verify else {})))
            emit(d.parent/f"rank-{r}.jsonl",tw)
            pin = self.pins["gdn_prefill_probe.py"]
            dtype = dict(output_dtype="torch.bfloat16",state_dtype="torch.float32")
            seq = []
            if verify:
                seq.append(dict(**ident,event="init",mode=mode,every=1,native=self.native,plugin=pin))
            else:
                hit = dict(**ident,**dtype,event="first_returned_step",native=self.native,
                           plugin=self.pins["gdn_candidate.py"],layout=pin,split=False,split_proof=None,
                           head_first=True,requests=2,scheduled=7170,q=[1,7168,4,128],v=[1,7168,12,128],
                           state=[1,12,128,128])
                emit(d/f"gdn-candidate-{r}.json",[hit])
            for i,(count,n,spec) in enumerate([(1,8064,0)]+[(2,7170,1)]*(mixed+1),1):
                q = n-2*spec
                step = dict(requests=count,scheduled=n,spec=spec,taken=48)
                if verify:
                    for call in range(1,49):
                        seq.append(dict(rank=r,step=i,event="pair",call=call,eligible_id=(i-1)*48+call,
                                        rows=q,reverse=call%2==0,output_equal=True,state_equal=True,
                                        output_finite=True,state_finite=True,ok=True,native_ms=2.,
                                        candidate_ms=1.,**dtype))
                    seq.append(dict(**step,rank=r,step=i,event="step",returned=True,calls=48,eligible=48,
                                    checked=48,skips={},q=[1,q,4,128],v=[1,q,12,128],views=[True]*3))
                else:
                    seq.append(dict(**step,qrows=q))
            emit(d/(f"gdn-prefill-{r}.jsonl" if verify else f"gdn-candidate-{r}.jsonl"),seq)
        return b

    def test_q32_patched_entry(self):
        general = dict(plugins=["q38_weave"],graph_logs_present=True,
                       formal_comparison=False,measured_exact=19)
        for mode in ("measure","verify"):
            b = self.stage(mode,70)
            emit(b.parent/"exit_code",[0])
            emit(b/"cleanup.json",[dict(server_exit=0)])
            plan = dict(spec=self.audit.read(self.new/(mode+".json")),simultaneous=True,
                        plugin_hashes=self.pins,baseline="ppas-q32-A-probe02.zpMY6PPS")
            emit(b/"ENTRY_PLAN.json",[plan])
            report = load(self.new,"audit_live").inspect(b.parent,general)
            self.assertEqual(report["gdn21"]["calls_per_rank"],72*48)
            self.assertEqual(report["gdn21"]["mixed_per_rank"],71)
            self.assertEqual(report["eligible_steps"],71)
            self.assertEqual(report["measured_http_exact"],19)

    def test_pair_and_replay(self):
        q64 = load(self.new,"q64_audit")
        v,m = [q64.inspect_workers(self.stage(mode),self.pins,[7170,7170],mode)
               for mode in ("verify","measure")]
        self.assertEqual(v["gdn21"]["generation_replays"],[4])
        self.assertEqual(v["gdn21"]["checked_calls"],4*48*3)
        self.assertEqual(m["gdn21"]["checked_calls"],0)
        def report(w):
            return dict(owner=w["mode"],mode=w["mode"],workers=w,manifest_sha256="v",
                        measured_exact=32,plugin_hashes=self.pins,B=dict(selected_rows={"7170":2},
                        eligible_steps=2),verification=dict(owner="verify",manifest_sha256="v"))
        left,right = report(v),report(m)
        self.assertTrue(self.audit.compare(left,right)["all_row_widths_verified"])
        right["B"]["selected_rows"]["7184"]=1
        self.assertEqual(self.audit.compare(left,right)["uncovered_rows"]["tw"],[7184])
        def short(w):
            return dict(owner=w["mode"],mode=w["mode"],pins=self.pins,gdn21=w["gdn21"],
                        eligible_steps=2,selected_rows=[7170],measured_http_exact=19,
                        boundary_checks=w["same_input_boundary_checks"])
        m["gdn21"]["mixed_q_rows"].append(7000)
        outcome = self.audit.compare(short(v),short(m))
        self.assertEqual(outcome["uncovered_rows"]["gdn_mixed"],[7000])
        self.assertFalse(outcome["free_measured_requests_exact"])

    def test_missing_suffix_even_all_ranks(self):
        b = self.stage("verify")
        for p in (b/"q38_weave"/"gdn21").glob("*.jsonl"):
            emit(p,list(self.audit.rows(p))[:-49])
        with self.assertRaisesRegex(ValueError,"prefill gap"):
            self.audit.inspect_gdn(b,self.pins,"verify")

    def test_bad_values_missing_hits_and_wrong_pid(self):
        b = self.stage("verify")
        p = b/"q38_weave"/"gdn21"/"gdn-prefill-3.jsonl"
        events = list(self.audit.rows(p))
        for key in ("state_equal","output_equal","state_finite","output_finite"):
            events[1][key] = False
            emit(p,events)
            with self.assertRaisesRegex(ValueError,"failed verification"):
                self.audit.inspect_gdn(b,self.pins,"verify")
            events[1][key] = True
        events[0]["pid"] += 1
        emit(p,events)
        with self.assertRaisesRegex(ValueError,"worker"):
            self.audit.inspect_gdn(b,self.pins,"verify")
        b = self.stage("measure")
        p = b/"q38_weave"/"gdn21"/"gdn-candidate-2.jsonl"
        events = list(self.audit.rows(p))
        events[-1]["taken"] -= 1
        emit(p,events)
        with self.assertRaisesRegex(ValueError,"coverage mismatch"):
            self.audit.inspect_gdn(b,self.pins,"measure")


if __name__=="__main__":
    unittest.main()
