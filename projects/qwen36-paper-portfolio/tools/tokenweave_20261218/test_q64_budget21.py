"""Local-only budget tests with generated ALT/GDN deployments and fake requests."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import alt_deploy as alt
import gdn21_deploy as gen
import lean_depth
import lean_variant
import q64_budget21 as q

CAP_DIR = gen.HERE.parents[2]/"sparse-prefix-ascend"/"tools"
GDN = gen.HERE.parent/"gdn_prefill_20261218"


def write(path,value):
    path.write_bytes(json.dumps(value,sort_keys=True).encode())


class TestBudget(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scope = Path(temp.name).resolve()
        depth,self.alt,self.new = [self.scope/x for x in ("depth","alt","gdn")]
        lean_variant.materialize(depth,lean_depth.render(alt.HERE,alt.HERE/"tw_lean.py",6,6),True)
        alt.deploy(depth,self.alt,True)
        self.manifest = gen.deploy(self.alt,self.new,GDN,True)["manifest_sha256"]
        self.old,self.variant,self.source = q.payload(self.new,self.manifest,CAP_DIR)
        self.root = self.scope/"owner"/"candidate"
        self.root.mkdir(parents=True)
        self.receipt = self.root/q.RECEIPT
        self.window = self.scope/"window.json"
        self.entry = self.root/"ENTRY_PLAN.json"
        self.budget = q.VerifyBudget(self.source)
        self.calls = []
        self.ready = 1100
        self.requests = []
        def request(base,key,alias,row,out,deadline,gate=None):
            self.assertIs(deadline,self.deadline)
            if gate is not None:
                gate.wait(timeout=5)
            self.requests.append(key)
            return dict(ok=True)
        def deadline(until,seconds):
            self.calls.append((until,seconds))
            self.deadline = NS(remaining=lambda:min(seconds,until-self.ready-180))
            return self.deadline
        self.wire = NS(Deadline=deadline,request_case=request)
        self.ctx = NS(scope=self.scope,wire=self.wire)
        self.configure()

    def configure(self,stop=6000):
        write(self.window,dict(boot_id="boot",uid=99,physical_npu=[2,3,4,5],boottime_stop_seconds=stop))
        self.plan = dict(arm="B",window_sha=q.pin(self.window),pins=dict(launcher=q.CAP),mp_sha=q.MP,
                         launcher_sha=self.source["original_source_sha256"],
                         auditor_sha=self.source["auditor_sha256"],verification=None,
                         spec=json.loads((self.new/"verify.json").read_bytes()),
                         simultaneous=True,formal_comparison=False)
        write(self.entry,self.plan)

    def begin(self,mode="verify"):
        with patch.object(q,"clock",return_value=1000),patch.object(Path,"read_text",return_value="boot"),\
                patch.object(q.os,"getuid",return_value=99,create=True):
            return self.budget.begin(self.ctx,self.root,self.plan,mode,None)

    def collect(self):
        until = self.begin()
        with patch.object(q,"clock",return_value=self.ready):
            return self.ctx.wire.Deadline(until,1500)

    def test_exact_source_and_original_plan(self):
        for d in (self.alt,self.new):
            old,new,identity = q.payload(d,q.pin(d/gen.MANIFEST),CAP_DIR)
            self.assertEqual(new.replace(q.NEW,q.OLD),old)
            self.assertNotEqual(identity["original_source_sha256"],identity["effective_source_sha256"])
            def module(source):
                with patch.dict(sys.modules),patch.object(sys,"path",list(sys.path)):
                    sys.modules.pop("q64_audit",None)
                    return q.launcher(d,source,q.VerifyBudget(identity))
            native,wrapped = module(old),module(new)
            mp = native.load(d/"mp_run.py",q.MP)
            h = NS(BASE="native",check=q.check,sha=q.pin,EXEC=self.scope)
            wire = NS(SSE_LINE_MAX=2**20,SSE_FILE_MAX=8*2**20)
            cap = NS(command=lambda *a:["same","argv"],LENGTH=65536)
            ctx = NS(h=h,cap=cap,wire=wire,mp=mp,scope=self.scope,original={},pins={},env_sha="env")
            for mode in ("measure","verify"):
                self.assertEqual(native.expected(ctx,self.root,mode,1,None),
                                 wrapped.expected(ctx,self.root,mode,1,None))
            self.assertEqual((d/"q64_live.py").read_bytes(),old)
            self.assertEqual(q.pin(CAP_DIR/"capacity_q64.py"),q.CAP)
        with self.assertRaisesRegex(ValueError,"manifest"):
            q.payload(self.alt,self.manifest,CAP_DIR)
        bad = self.scope/"capacity_q64.py"
        bad.write_bytes((CAP_DIR/"capacity_q64.py").read_bytes().replace(b"1500",b"2250"))
        with self.assertRaisesRegex(ValueError,"CAP"):
            q.payload(self.new,self.manifest,self.scope)
        (self.new/"verify.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"deployment drift"):
            q.payload(self.new,self.manifest,CAP_DIR)

    def test_original_collector_two_warmups_and_32_simultaneous(self):
        with patch.dict(sys.modules),patch.object(sys,"path",list(sys.path)):
            sys.modules.pop("q64_audit",None)
            live = q.launcher(self.new,self.variant,self.budget)
            cap = live.load(CAP_DIR/"capacity_q64.py",q.CAP)
        cap.watch = lambda *a:None
        cap.time = NS(monotonic_ns=time.monotonic_ns,sleep=lambda _:time.sleep(.001))
        results = []
        run = NS(ALIAS="Q",KEYS=list(range(34)),write=lambda _,x:results.append(x))
        original = self.entry.read_bytes()
        until = self.begin()
        with patch.object(q,"clock",return_value=self.ready):
            cap.collect(run,self.ctx.wire,run.KEYS,1,self.root,until)
        self.assertEqual(self.requests[:2],[0,1])
        self.assertEqual(sorted(self.requests[2:]),list(range(2,34)))
        self.assertEqual(len(results[0]["measured"]),32)
        self.assertEqual(self.calls,[(3850,2250)])
        self.assertEqual(self.entry.read_bytes(),original)
        self.assertEqual(q.replay(self.root,self.source,self.scope)["remaining"],2250)
        self.wire.Deadline(12345,1500)
        self.assertEqual(self.calls[-1],(12345,1500))

    def test_lease_shortens_actual_budget(self):
        self.configure(2400)
        self.collect()
        self.assertEqual(self.calls,[(2300,2250)])
        self.assertEqual(q.replay(self.root,self.source,self.scope)["remaining"],1020)

    def test_patched_start_with_real_staging_and_stub_server(self):
        with patch.dict(sys.modules),patch.object(sys,"path",list(sys.path)):
            sys.modules.pop("q64_audit",None)
            live = q.launcher(self.new,self.variant,self.budget)
            mp = live.load(self.new/"mp_run.py",q.MP)
            cap = live.load(CAP_DIR/"capacity_q64.py",q.CAP)
        owner = self.scope/"verify2"
        owner.mkdir()
        root = owner/"candidate"
        calls = []
        proc = NS(pid=217,returncode=0)
        def start(argv,env,path):
            self.assertEqual(path,root)
            self.assertEqual(argv,["fake"])
            self.assertEqual(env["Q38_WEAVE_MODE"],"verify")
            calls.append("start")
            return proc
        h = NS(BASE="native",check=q.check,sha=q.pin,EXEC=self.scope,write=write,owner_dir=lambda:owner,
               start=start,ready=lambda *args:calls.append("ready"),stop=lambda *args:calls.append("stop"),
               open_port=lambda:8855,KEYS=list(range(34)),ALIAS="Q")
        self.wire.SSE_LINE_MAX,self.wire.SSE_FILE_MAX = 2**20,8*2**20
        cap.command = lambda *a:["fake"]
        cap.watch = lambda *args:None
        cap.time = NS(monotonic_ns=time.monotonic_ns,sleep=lambda _:time.sleep(.001))
        ctx = NS(scope=self.scope,wire=self.wire,h=h,mp=mp,cap=cap,original=[],prompts=h.KEYS,
                 env={},env_sha=live.sha_env({}),pins={"launcher":q.CAP})
        plan = live.expected(ctx,root,"verify",8855,None)[0]
        with patch.object(q,"clock",side_effect=[1000,self.ready]),patch.dict(q.os.environ),\
                patch.object(Path,"read_text",side_effect=["boot",") "+"1 "*20]),\
                patch.object(q.os,"getuid",return_value=99,create=True),\
                patch.object(live.signal,"signal"),redirect_stdout(io.StringIO()):
            live.start(NS(**vars(ctx)),"verify",None)
        self.assertEqual(calls,["start","ready","stop"])
        self.assertEqual(json.loads((root/"ENTRY_PLAN.json").read_bytes()),plan)
        self.assertEqual(q.replay(root,self.source,self.scope)["remaining"],2250)
        result = json.loads((root/"client"/"CLIENT_RESULT.json").read_bytes())
        self.assertEqual((result["arm"],len(result["measured"])),("candidate",32))
        self.assertIs(ctx.wire,self.wire)

    def test_reject_measure_duplicate_or_bad_deadline(self):
        with self.assertRaisesRegex(ValueError,"verify only"):
            self.begin("measure")
        until = self.begin()
        for args in ((until,2100),(until+1,1500)):
            with self.assertRaisesRegex(ValueError,"CAP"):
                self.ctx.wire.Deadline(*args)
        with patch.object(q,"clock",return_value=self.ready):
            self.ctx.wire.Deadline(until,1500)
        with self.assertRaisesRegex(ValueError,"CAP"):
            self.ctx.wire.Deadline(until,1500)
        with self.assertRaisesRegex(ValueError,"verify only"):
            self.begin()

    def test_reject_expired_or_changed_window(self):
        self.configure(1280)
        with self.assertRaisesRegex(ValueError,"remaining"):
            self.begin()
        self.configure()
        self.budget = q.VerifyBudget(self.source)
        until = self.begin()
        write(self.window,dict(boottime_stop_seconds=9000))
        with self.assertRaisesRegex(ValueError,"window drift"):
            self.ctx.wire.Deadline(until,1500)
        self.assertFalse(self.calls)

    def test_receipt_rejects_late_or_unbounded_transport(self):
        until = self.begin()
        self.wire.Deadline = lambda *args:NS(remaining=lambda:2251)
        with patch.object(q,"clock",return_value=until-179):
            with self.assertRaisesRegex(ValueError,"late"):
                self.ctx.wire.Deadline(until,1500)
        self.budget.called = False
        with patch.object(q,"clock",return_value=self.ready):
            with self.assertRaisesRegex(ValueError,"unbounded"):
                self.ctx.wire.Deadline(until,1500)
        self.assertFalse(self.receipt.exists())

    def test_replay_rejects_receipt_drift(self):
        self.collect()
        rec = json.loads(self.receipt.read_bytes())
        for edit in (dict(remaining=3000),dict(until=3800),dict(start=0),dict(owner="x"),
                     dict(source=dict(self.source,collect_seconds=1500)),dict(ready=float("nan"))):
            write(self.receipt,dict(rec,**edit))
            with self.assertRaises(ValueError):
                q.replay(self.root,self.source,self.scope)
        write(self.receipt,rec)
        write(self.entry,dict(self.plan,verification={}))
        with self.assertRaisesRegex(ValueError,"verify plan"):
            q.replay(self.root,self.source,self.scope)

    def test_original_reopen_and_exit_two_preserved(self):
        seen = []
        def reopen(*args):
            seen.append(args[2:4])
            return dict(mode="verify",formal_comparison=False,diagnostic_only=True,exact_streams=19)
        fake = NS(setup=lambda *a:self.ctx,reopen=reopen)
        argv = ["wrapper","audit","--deploy",str(self.new),"--manifest-sha256",self.manifest,
                "--helpers",str(CAP_DIR),"--frozen",str(self.entry),"--lists",str(self.scope),
                "--owner",str(self.root.parent),"--mode","verify"]
        def audit(*args):
            stream = io.StringIO()
            with patch.object(sys,"argv",argv+list(args)),patch.object(q,"launcher",return_value=fake),\
                    redirect_stdout(stream),self.assertRaises(SystemExit) as exc:
                q.main()
            self.assertEqual(exc.exception.code,2)
            result = json.loads(stream.getvalue())
            self.assertFalse(result["formal_comparison"])
            return result["verify_budget"]
        self.assertTrue(audit("--legacy")["actual_deadline_unproven"])
        with self.assertRaisesRegex(ValueError,"regular file"):
            audit()
        self.collect()
        self.assertEqual(audit()["remaining"],2250)
        with self.assertRaisesRegex(ValueError,"legacy"):
            audit("--legacy")
        self.assertEqual(seen,[("verify",None)]*4)


if __name__=="__main__":
    unittest.main()
