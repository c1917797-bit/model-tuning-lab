"""CPU-only Q64 launcher tests. Real LF site, replay contract, TP4 logs and SSE fixtures."""
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import first22 as free
import free_compare as fc
import q64_budget21 as budget
import test_alt_wave as fixture
import test_observe
import tri21_deploy
import tw_wave
import wave22 as wave
from q64_audit import digest, read

L=65536
token=free.obs.token_hash


def emit(path,records):
    with path.open("x",encoding="utf-8") as file:
        for record in records:
            print(json.dumps(record,separators=(",",":")),file=file)


def closed(owner):
    emit(owner/"exit_code",[0])
    (owner/"SHA256SUMS").write_text(digest(owner/"exit_code")+"  exit_code\n")


class Launch(unittest.TestCase):
    def setUp(self):
        site=fixture.TestAltWave()
        site.setUp()
        self.addCleanup(site.doCleanups)
        self.site=site
        self.root=site.root
        self.deploy=self.root/"tw21tl"
        tri21_deploy.deploy(site.folder,self.deploy,True)
        pins=wave.VARIANT(self.deploy)
        self.assertEqual(pins["tw_lean.py"],tri21_deploy.CANDIDATE)
        self.assertIn(pins["q64_audit.py"],budget.ABI[pins["q64_live.py"]])
        self.assertEqual(digest(wave.old.__file__),wave.ALT_ENTRY)
        self.assertEqual(digest(budget.__file__),wave.BUDGET)
        self.proof_owner=self.root/wave.PROOF
        (self.proof_owner/"candidate").mkdir(parents=True)
        emit(self.proof_owner/"candidate/ENTRY_PLAN.json",[dict(arm="B",mode="verify")])
        closed(self.proof_owner)
        self.wrapper=self.root/"tw21paper/q64_budget21.py"
        self.wrapper.parent.mkdir()
        self.wrapper.write_bytes(Path(budget.__file__).read_bytes())
        self.prior=dict(owner=wave.PROOF,mode="verify",prompts_sha="input",exact_streams=31,
            plugin_hashes={k:pins[k] for k in wave.TW},
            verify_budget=dict(source=dict(manifest_sha256=wave.MANIFEST)),
            B=dict(eligible_steps=1,selected_rows={"7170":1}),
            workers=dict(observed_steps_per_rank=1,same_input_boundary_checks=756,first_hit_only=False))
        self.report=self.deploy/"tw21-tv64.json"
        emit(self.report,[self.prior])

    def setup_context(self,ordered=False):
        ctx=self.site.context(L)
        with patch.object(wave,"REPORT",digest(self.report)),patch.object(
                wave.old,"replay",return_value=self.prior) as replay,patch.object(
                free.base,"setup",return_value=ctx):
            if ordered:
                wave.bind(ctx,self.site.helpers,self.site.frozen)
            else:
                ctx=free.setup(self.site.helpers,self.site.frozen)
            folder,argv,rc=replay.call_args.args
            self.assertEqual(folder,self.deploy)
            self.assertEqual(rc,(2,))
            self.assertEqual(argv,[self.wrapper,"audit","--deploy",self.deploy,
                "--manifest-sha256",wave.MANIFEST,"--helpers",self.site.helpers,
                "--frozen",self.site.frozen,"--lists",self.deploy,"--mode","verify",
                "--owner",self.proof_owner])
            self.assertEqual(ctx.proof["selected_rows"],[7170])
            self.assertEqual(ctx.proof["plan_sha256"],digest(self.proof_owner/"candidate/ENTRY_PLAN.json"))
            self.assertTrue(ctx.proof["coverage_only"])
        return ctx

    def stage(self,ctx,role,ordered=False):
        name=(("ordered" if ordered else "free")+"-"+role)
        if ordered and role=="Aobs":
            name=wave.old.CONTROLS[L][0]
        root=self.root/name/role
        root.mkdir(parents=True)
        root=root.resolve(strict=True)
        launch=(wave if role=="Bobs" else wave.old.parent) if ordered else free
        plan,tree=launch.expected(ctx,root,role,1)
        env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
        self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
        free.base.q64.check_site(root,tree)
        self.assertEqual(env["Q38_OBSERVE_LENGTH"],"65536")
        self.assertEqual("Q38_WAVE" in env,ordered)
        self.assertEqual("Q38_WEAVE_MODE" in env,role=="Bobs")
        # A previously deployed ordered adapter may record its parent template.
        # Pin that behavior to the original adapter bytes only.
        legacy="4bb4b849ae747ca132561768ad90a9195f68aeeb1a9239cf932ee6c4d90e907e"
        driver=digest(launch.__file__)
        self.assertEqual(plan["launcher_sha"],wave.ALT_ENTRY if ordered and driver==legacy else driver)
        if ordered and role=="Aobs":
            self.assertIsNone(plan["depth_source"])
        elif ordered:
            self.assertEqual(plan["alt_source"],wave.MANIFEST)
            self.assertEqual(plan["reused_control"],wave.old.CONTROLS[L][0])
        else:
            self.assertEqual(pins["tw_observe.py"],free.RENDER)
            self.assertEqual(plan["prior_boundary"],ctx.proof)
        if role=="Bobs":
            self.assertEqual(env["Q38_WEAVE_MODE"],"measure")
            self.assertEqual({k:pins[k] for k in wave.TW},self.prior["plugin_hashes"])
        emit(root/"ENTRY_PLAN.json",[plan])
        return root

    def test_sites_and_access(self):
        self.stage(self.setup_context(True),"Bobs",True)
        ctx=self.setup_context()
        self.stage(ctx,"Aobs")
        self.stage(ctx,"Bobs")
        with self.assertRaises(ValueError):
            free.spec("Aobs",32768)
        with patch.object(wave.old,"replay") as old:
            with self.assertRaisesRegex(ValueError,"prior hashes"):
                wave.bind(self.site.context(L),self.site.helpers,self.site.frozen)
            old.assert_not_called()

    def test_independent_replay_drift_and_missing_boundaries(self):
        with patch.object(wave,"REPORT",digest(self.report)),patch.object(
                wave.old,"replay",return_value=dict(self.prior,exact_streams=34)):
            with self.assertRaisesRegex(ValueError,"independent Q64 proof"):
                wave.bind(self.site.context(L),self.site.helpers,self.site.frozen)
        ctx=self.setup_context()
        for bad in (dict(first_hit_only=True),dict(same_input_boundary_checks=755),dict(observed_steps_per_rank=2)):
            doc=dict(self.prior,workers=dict(self.prior["workers"],**bad))
            with self.assertRaises(ValueError):
                wave.validate(doc,ctx.variant_pins,ctx)
        for kw in (dict(prompts_sha="other"),dict(mode="measure"),dict(owner="other"),
                   dict(plugin_hashes={}),dict(B=dict(eligible_steps=1,selected_rows={"7170":2}))):
            with self.assertRaises(ValueError):
                wave.validate(dict(self.prior,**kw),ctx.variant_pins,ctx)

    def observed_files(self,ctx,role,ordered=False):
        # Synthetic IDs and pressure are local to the test. The arm parser still
        # consumes raw SSE, all four unmodified trace streams and the first probe.
        root=self.stage(ctx,role,ordered)
        closed(root.parent)
        pins=read(root/"ENTRY_PLAN.json")["plugin_hashes"]
        b=role=="Bobs"
        pid=87 if b else 56
        emit(root/"pid.json",[dict(pid=pid)])
        emit(root/"cleanup.json",[dict(pid=pid,server_exit=0)])
        frames,cases,shapes=test_observe.fixture(L)
        ctx.prompts=[[i] for i in range(34)]
        keys=list(map(token,ctx.prompts))
        emission=[]
        streams=[]
        for step,(frame,geo) in enumerate(zip(frames,shapes),1):
            rows=frame["rows"]
            pos=flat=0
            for slot,row in enumerate(rows):
                i,start,q,count=row
                row[0]=keys[i]
                if start+q==L:
                    # request-04 differs at its first token. Test agreement
                    # between logit attribution, slot traces and complete SSE.
                    chosen=8 if b and i==6 else 7
                    cases[i]["ids"][0]=chosen
                    frame["results"][slot]=[1,None,token([chosen]),token([chosen]),None]
                    emission.append(dict(step=step,slot=slot,prompt=keys[i],width=len(rows),
                        q=q,start=start,offset=pos,query_rows=geo[1]+geo[3],
                        flat=flat,score_rows=sum(1+t[3] for t in rows),
                        top1=token([chosen]),top2=token([9]),margin=1.,choice=token([chosen]),
                        hidden=dict(width=5120,dtype="torch.bfloat16",sha256="a"*64),
                        logits=dict(width=12345,dtype="torch.float32",sha256=str(chosen)*64)))
                flat+=1+count
                pos+=q
            streams.append(dict(step=step,rows=rows,results=frame["results"]))
        for rank in range(4):
            head=dict(rank=rank,logical=rank,physical=rank+2,length=L,pid=100*pid+rank,
                      source=pins["tw_observe.py"])
            events=(dict(s,rank=rank,results=None if rank else s["results"]) for s in streams)
            emit(root/"q38_observe"/f"sample-{rank}.jsonl",[head,*events])
            if not rank and not ordered:
                (root/"q38_first22").mkdir()
                probe=dict(head,schema=free.first.SCHEMA,runner=free.first.RUNNER)
                emit(root/"q38_first22/rank-0.jsonl",[probe,*emission])
            if b:
                head.update(verify=False,source=pins["tw_live.py"],core=pins["tw_lean.py"],
                    reference=pins["tw_stream.py"],capture=pins["tw_capture.py"],restore="select",buffers=6)
                emit(root/"q38_weave"/f"rank-{rank}.jsonl",[head,dict(step=1,n=7170,k=2304,calls=63)])
        log="FULL_DECODE_ONLY graph capturing\n"
        if b:
            log+=f"weave-stream-workspace {free.depth.RESERVE}\n"
        log+="".join(f"Iteration({i}): {p} context requests, {c} context tokens, {d} generation requests, "
                     f"{g} generation tokens, iteration elapsed time: 12.2 ms\n"
                     for i,(p,c,d,g) in enumerate(shapes,1))
        (root/"server.stdout").write_text(log)
        (root/"server.stderr").write_text("")
        emit(root/"capacity.jsonl",[dict(ns=1),dict(ns=10000)])
        timed=sum(1 for frame in frames if frame["rows"][0][0] not in keys[:2])
        ctx.cap.geometry=lambda *args:dict(excess_context_rows=0,warmup_context_rows=2*L,
            steps=timed,pure_decode_widths=Counter(d for p,c,d,g in shapes[-timed:] if d and not p))
        ctx.cap.pressure=lambda samples:dict(preemptions=0,running_peak_sampled=2)
        release=1000+pid
        client=root/"client"
        client.mkdir()
        emit(client/"CLIENT_RESULT.json",[dict(arm=role,diagnostic_only=True,error=None,
                concurrency=32,warmups=[dict(ok=True)]*2,measured=[dict(ok=True)]*32,release_ns=release)])
        hashes=[]
        for i,key in enumerate(fc.KEYS):
            path=client/key
            path.mkdir()
            emit(path/"request.json",[dict(prompt=ctx.prompts[i])])
            hashes.append(digest(path/"request.json"))
            response=f"synthetic-{role}-{i}"
            ids=cases[i]["ids"]
            chunks=[ids[:1]]+[ids[j:j+2] for j in range(1,512,2)]
            first=100*i+50 if i<2 else release+100+i
            submit=100*i+10 if i<2 else release+i
            events=[dict(received_ns=first,token_ids=chunk) for chunk in chunks]
            raw=[dict(id=response,choices=[dict(index=0,token_ids=c)]) for c in chunks]
            raw.append(dict(id=response,choices=[dict(index=0,finish_reason="length")],
                usage=dict(completion_tokens=512,prompt_tokens=L,prompt_tokens_details=dict(cached_tokens=0))))
            (path/"response.sse").write_bytes(("".join("data: "+json.dumps(r)+"\n\n"
                    for r in raw)+"data: [DONE]\n\n").encode())
            emit(path/"receipt.json",[dict(events=events,request_sha256=hashes[-1],error=None,
                 key=key,http_status=200,response_id=response,output_token_ids=ids,submit_ns=submit,
                 done_ns=first+30,sse_sha256=digest(path/"response.sse"))])
        if ordered:
            self.enqueue(root,pins["tw_wave.py"],keys,release)
        return root.parent,fc.sha("".join(hashes).encode())

    def enqueue(self,root,pin,keys,release):
        api=[]
        core=[]
        for i in [0,1,*sorted(range(2,34),key=keys.__getitem__)]:
            rid=f"request-{i}"
            size=1 if i<2 else 32
            order=0 if i<2 else len(api)-2
            visible=100*i+10 if i<2 else release+i
            ready=100*i+20 if i<2 else release+40
            dispatch=ready+5+order
            api.append(dict(key=keys[i],rid=rid,priority=0,size=size,order=order,
                capacity=size,reason="capacity",arrival=max(0,i-2),wave=min(i+1,3),
                visible=visible,ready=ready,dispatch=dispatch,sent=dispatch+1))
            core.append(dict(rid=rid,tokens=L,priority=0,queued=dispatch+2))
        for label,pid,names,rows in [("api",101,tw_wave.API,api),("core",102,tw_wave.CORE,core)]:
            head=dict(role=label,pid=pid,source=pin,pins={k:tw_wave.FILES[k] for k in names},
                      wait_ms=tw_wave.WAIT_MS)
            emit(root/"q38_wave"/f"{label}-{pid}.jsonl",[head,*rows])

    def test_ordered_reopen_prior_and_compare_three_piece(self):
        prior=wave.old.parent.configure(self.site.context(L),self.root/"tw19depth6")
        ctx=self.setup_context(True)
        a,pin=self.observed_files(prior,"Aobs",True)
        b,other=self.observed_files(ctx,"Bobs",True)
        self.assertEqual(pin,other)
        with patch.dict(fc.INPUTS,{L:("synthetic",pin,0)}):
            reference=free.depth.audit(prior,a,"Aobs")
            name,rel,_=wave.old.CONTROLS[L]
            receipt=self.root/rel
            receipt.parent.mkdir()
            emit(receipt,[dict(Aobs=reference["summary"])])
            with patch.dict(wave.old.CONTROLS,{L:(name,rel,digest(receipt))}):
                reopened=wave.old.control(ctx,self.root)
            # The B plan was staged with the real control digest.
            result=wave.audit(ctx,reopened,b)
        self.assertTrue(result["comparison"]["same_actual_enqueue_order"])
        self.assertEqual(result["comparison"]["measured_exact"],31)
        self.assertEqual(result["comparison"]["warm_exact"],2)
        self.assertEqual(result["rows_without_prior_coverage"],[])
        self.assertEqual(result["alt_source"],wave.MANIFEST)
        self.assertFalse(result["native_free_scheduling"])
        json.dumps(result,sort_keys=True,allow_nan=False)

    def test_free_arms_all_four_rank_traces_and_observations(self):
        ctx=self.setup_context()
        a,pin=self.observed_files(ctx,"Aobs")
        b,other=self.observed_files(ctx,"Bobs")
        self.assertEqual(pin,other)
        with patch.dict(fc.INPUTS,{L:("synthetic",pin,0)}):
            result=free.compare(ctx,a,b)
        self.assertEqual(result["initial"]["first_mismatch_keys"],["request-04"])
        self.assertEqual(result["full"]["first_token_differences"],1)
        self.assertEqual(result["full"]["differences"]["request-04"]["first_difference"],1)
        self.assertEqual(result["full"]["warm_exact"],2)
        self.assertEqual(result["full"]["measured_exact"],31)
        self.assertEqual(result["uncovered_rows"],[])
        self.assertEqual(result["Bobs"]["depth_deployment"],wave.MANIFEST)
        self.assertTrue(result["Bobs"]["weave"]["first_hit_only"])
        self.assertFalse(result["numerical_gate_passed"])
        json.dumps(result,sort_keys=True,allow_nan=False)
        with patch.object(free,"setup",return_value=ctx),patch.object(
                free,"compare",return_value=result),patch.object(
                sys,"argv",["first22.py","audit","Bobs","--owner",str(b),"--control",str(a),
                            "--frozen",str(self.site.frozen),"--helpers",str(self.site.helpers)]):
            output=io.StringIO()
            with contextlib.redirect_stdout(output),self.assertRaises(SystemExit) as exc:
                free.main()
            self.assertEqual(exc.exception.code,2)
            self.assertEqual(json.loads(output.getvalue())["full"]["measured_exact"],31)


if __name__=="__main__":
    unittest.main()
