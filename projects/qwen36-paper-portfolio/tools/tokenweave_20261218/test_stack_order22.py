"""CPU-only exercise of both observer ABIs, site generation, receipts and refusal paths."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import stack_order22 as s
import test_launch22 as launcher
import test_observe
import test_stack64_deploy22 as build
import vtc22b as vtc


def emit(path,*rows):
    launcher.emit(path,rows)


def direct(trace,verify,pid=8700):
    d = trace/"vtc22"
    d.mkdir()
    mode = "verify" if verify else "measure"
    for r in range(4):
        head = dict(rank=r,logical=r,pid=pid+r,physical=r+2,event="init",mode=mode,
                    native=vtc.PINS,sha=s.SITE["vtc22.py"])
        emit(d/f"vtc22-{r}.jsonl",head,dict(event="bound",rank=r,layers=vtc.LAYERS),
             dict(event="mixed",rank=r,step=1,requests=2,scheduled=7170,spec=1,
                  shape=[2,7168,0,2],readbacks=1,checked=48 if verify else 0,
                  hits=vtc.LAYERS,calls=vtc.LAYERS,fallback={},failed=[]))
        if verify:
            emit(trace/f"rank-{r}.jsonl",dict(rank=r,pid=pid+r,physical=r+2,buffers=6,
                    restore="select",verify=True,source=s.SITE["tw_live.py"],
                    core=s.SITE["tw_lean.py"],capture=s.SITE["tw_capture.py"],
                    reference=s.SITE["tw_stream.py"]),
                 dict(step=1,n=7170,k=2304,calls=63,checks=189,failed=[],
                      input_checks=189,input_failed=[]))


def prior(ctx):
    long = ctx.length == s.Q64
    directory = ctx.scope/("tw22stack64" if long else "tw22stack")
    directory.mkdir(exist_ok=True)
    tag = "tw22-sv64" if long else "tw22-sv32"
    owner = ctx.scope/(tag+".mock")
    trace = owner/"candidate"/"q38_weave"
    trace.mkdir(parents=True)
    emit(owner/"exit_code",0)
    direct(trace,True)
    stats,_,_,_ = s.receipts(trace,"verify")
    projection = dict(mode="verify",owner=owner.name,pins=s.SITE,selected_rows=[7170],
                      eligible_steps=1,true_same_input_check=True,boundary_checks=756)
    coverage = dict(stats,owner=owner.name,mode="verify")
    path = directory/(tag+(".json" if long else "-audit.json"))
    if long:
        emit(path,dict(mode="verify",owner=owner.name,plugin_hashes=s.SITE))
        coverage.update(projection=dict(projection,report_sha256=s.digest(path)))
    else:
        emit(path,projection)
        coverage.update(projection_sha256=s.digest(path))
    emit(directory/(tag+"-coverage.json"),coverage)
    emit(directory/(tag+("-extra.json" if long else "-input.json")),
         dict(owner=owner.name,manifest_sha256=s.STACK if long else s.SHORT,
              trace_sha256=list(stats["projection_worker_sha256"].values()),
              boundary_checks=756,actual_input_checks=756,verified_steps=1))
    s.bind_prior(ctx,ctx.scope)
    return trace


def admission(root,pin,keys,release):
    api,core = [],[]
    for i,k in enumerate(keys):
        ready = 100*i+20 if i<2 else release+40
        rank = max(0,i-2)
        dispatch = ready+1+rank
        size = 1 if i<2 else 32
        api.append(dict(key=k,rid=str(i),priority=0,size=size,order=rank,capacity=size,
                        reason="capacity",arrival=rank,wave=min(i+1,3),
                        visible=100*i+10 if i<2 else release+i,ready=ready,dispatch=dispatch,sent=dispatch+2))
        core.append(dict(rid=str(i),priority=0,queued=dispatch+1,tokens=int(s.read(root/"ENTRY_PLAN.json")["plugin_env"]["Q38_OBSERVE_LENGTH"])))
    for label,pid,names,rows in [("api",101,s.nat.tw_wave.API,api),("core",102,s.nat.tw_wave.CORE,core)]:
        head = dict(role=label,pid=pid,source=pin,pins={k:s.nat.tw_wave.FILES[k] for k in names},
                    wait_ms=s.nat.tw_wave.WAIT_MS)
        emit(root/"q38_wave"/f"{label}-{pid}.jsonl",head,*rows)


class Replay(unittest.TestCase):
    def setUp(self):
        b = build.Stack64()
        b.setUp()
        self.addCleanup(b.doCleanups)
        self.root,self.deploy = b.root,b.new
        emit(self.root/"window.json",{})
        self.inspector = s.deployment(self.deploy)

    def context(self,length):
        command = lambda *_:["--max-model-len",str(length+512)]
        h = NS(BASE="ascend",sha=s.digest,check=s.check,EXEC=self.root,command=command)
        mp = s.base.q64.load(self.deploy/"mp_run.py",s.base.q64.MP)
        mp.HERE = s.HERE
        pins = {k:v for k,v in s.SITE.items() if k != "vtc22.py"}
        if length == s.Q64:
            mp.stage = s.private(mp.stage,HERE=s.free.Sources(self.deploy))
        return NS(scope=self.root,mp=mp,length=length,cap=NS(command=command),h=h,
                  baseline="base",original=[],env_sha="env",pins={},proof={},variant_pins=pins)

    def stage(self,ctx,role,ordered):
        folder = self.root/("mock-"+role)/role
        folder.mkdir(parents=True)
        fn = s.expected if role == "Bobs" else s.free.expected if ctx.length == s.Q64 else s.base.expected
        plan,tree = fn(ctx,folder,role,1)
        env,pins = ctx.mp.stage(ctx.h,folder,plan["spec"])
        self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
        s.base.q64.check_site(folder,tree)
        emit(folder/"ENTRY_PLAN.json",plan)
        return folder

    def files(self,ctx,role):
        b = role == "Bobs"
        site = NS(stage=self.stage,enqueue=lambda *a:None)
        owner,pin = launcher.Launch.observed_files(site,ctx,role,b and ctx.length == s.Q32)
        root = owner/role
        if ctx.length == s.Q32:
            # Warmup zero is cold. Warmup one and the 32 measured inputs hit 16,128.
            for k in s.free.obs.fc.KEYS[1:]:
                path = root/"client"/k
                raw = path/"response.sse"
                raw.write_bytes(raw.read_bytes().replace(b'"cached_tokens": 0',b'"cached_tokens": 16128'))
                receipt = path/"receipt.json"
                receipt.write_text(json.dumps(dict(s.read(receipt),sse_sha256=s.digest(raw))))
        if b:
            admission(root,ctx.rendered["tw_wave.py"],ctx.keys,1087)
            direct(root/"q38_weave",False)
        return owner,pin

    def exercise(self,length):
        ctx = self.context(length)
        a,pin = self.files(ctx,"Aobs")
        with patch.dict(s.free.obs.fc.INPUTS,{length:("input",pin,16128 if length == s.Q32 else 0)}):
            if length == s.Q32:
                left,x = s.free.obs.arm(ctx,a,"Aobs"),None
            else:
                left,x = s.free.inspect(ctx,a,"Aobs")
            s.configure(ctx,left,x,"test",self.deploy)
            plan,_ = s.expected(ctx,Path("/plan/Bobs"),"Bobs",1)
            self.assertEqual(set(plan["plugin_hashes"]),set(s.SITE)|{"tw_wave.py","tw_observe.py"})
            self.assertEqual(plan["plugin_env"]["Q38_WEAVE_MODE"],"measure")
            self.assertIsNone(plan["stack_verification"])
            with self.assertRaisesRegex(ValueError,"missing verification"):
                s.run(ctx)
            trace = prior(ctx)
            owner,other = self.files(ctx,"Bobs")
            self.assertEqual(pin,other)
            result = s.compare(ctx,left,x,owner)
            self.assertFalse(result["replay_exact"])
            self.assertFalse(result["gates"]["output"])
            self.assertTrue(result["gates"]["events"])
            self.assertTrue(result["gates"]["layout"])
            self.assertTrue(result["gates"]["gdn_coverage"])
            self.assertEqual(result["vtc22"]["direct_calls"],192)
            self.assertEqual(result["vtc22"]["verified_calls"],0)
            self.assertEqual(result["alignment"]["http"]["measured_exact"],31)
            self.assertEqual(result["first_probe"],length == s.Q64)
            if length == s.Q64:
                self.assertFalse(result["gates"]["first_logits"])
                self.assertEqual(result["initial"]["first_mismatch_keys"],["request-04"])
            json.dumps(result,sort_keys=True,allow_nan=False)
            path = trace/"vtc22"/"vtc22-3.jsonl"
            path.write_bytes(path.read_bytes().replace(b'"pid":8703',b'"pid":8704'))
            with self.assertRaisesRegex(ValueError,"VTC worker identity"):
                s.bind_prior(ctx,self.root)

    def test_matching_schedule_requires_all_events(self):
        ctx = self.context(s.Q32)
        ctx.binding,ctx.prior,ctx.keys = {},{},list(range(34))

        def independently_observed(pid):
            frames,cases,shapes = test_observe.fixture(s.Q32)
            events,_,steps,summary = s.free.obs.bind(frames,cases,s.Q32,shapes)
            return dict(release=1000+pid,pid=pid,summary=dict(summary,sse_set_sha256=str(pid)),
                        first=list(range(2,34)),dispatched=list(range(2,34)),
                        layout=[f["rows"] for f in frames],rows=list(cases.values()),
                        events=list(events.values()),steps=steps)

        a,b = independently_observed(1),independently_observed(2)
        with patch.object(s,"inspect",return_value=(b,None,{"unverified_shape_layer_count":0},[])):
            self.assertTrue(s.compare(ctx,a,None,self.root)["replay_exact"])
            b["events"][2][1] = b["events"][2][1]._replace(offset=42)
            failed = s.compare(ctx,a,None,self.root)
            self.assertFalse(failed["replay_exact"])
            self.assertTrue(failed["gates"]["output"])
            self.assertFalse(failed["gates"]["events"])

    def test_short(self):
        with patch.object(launcher,"L",s.Q32):
            self.exercise(s.Q32)

    def test_long(self):
        self.exercise(s.Q64)

    def test_shape_layer_must_have_actual_proof(self):
        ctx = self.context(s.Q32)
        folder = self.root/"measure"
        trace = folder/"q38_weave"
        (folder/"q38_observe").mkdir(parents=True)
        trace.mkdir()
        direct(trace,False)
        for r in range(4):
            emit(folder/"q38_observe"/f"sample-{r}.jsonl",dict(pid=8700+r))
            emit(trace/f"rank-{r}.jsonl",dict(rank=r,pid=8700+r,physical=r+2,buffers=6,
                 restore="select",verify=False,source=s.SITE["tw_live.py"],core=s.SITE["tw_lean.py"],
                 capture=s.SITE["tw_capture.py"],reference=s.SITE["tw_stream.py"]),
                 dict(step=1,n=7170,k=2304,calls=63))
        pins = {f"rank-{r}.jsonl":s.digest(trace/f"rank-{r}.jsonl") for r in range(4)}
        frame = [["x",32768,2,1],["y",16128,7168,0]]
        summary = dict(weave=dict(trace_sha256=pins,observed_steps_per_rank=1,first_hit_only=True),
                       eligible_steps=1)
        details,missing = s.check_direct(folder,dict(layout=[frame],summary=summary),ctx.length,
                                        dict(selected_rows=[7200]),{("2,7168,0,2",0)})
        self.assertEqual(missing,[7170])
        self.assertEqual(details["unverified_shape_layer_count"],47)


if __name__ == "__main__":
    unittest.main()
