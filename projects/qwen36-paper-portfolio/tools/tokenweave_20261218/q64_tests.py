"""CPU contract tests for the Q64 audit. These synthetic events do not prove speed."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import q64_audit as qa
import q64_live as ql


def line(i,p,c,d,g):
    return (f"Iteration({i}): {p} context requests, {c} context tokens, {d} generation requests, "
            f"{g} generation tokens, iteration elapsed time: 1000 ms")


def trace(root,pins,hits,verify=True):
    tr = root/"q38_weave"
    tr.mkdir(exist_ok=True)
    for r in range(4):
        rows = [dict(rank=r,physical=r+2,pid=391+r,verify=verify,source=pins["tw_live.py"],
                     core=pins["tw_stream.py"])]
        for i,n in enumerate(hits if verify else hits[:1],1):
            event = dict(step=i,n=n,k=((n+23)//24)*12,calls=63)
            if verify:
                event.update(checks=189,failed=[])
            rows.append(event)
        (tr/f"rank-{r}.jsonl").write_text("".join(json.dumps(a)+"\n" for a in rows))


class TestQ64(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pins = {"tw_live.py":"a","tw_stream.py":"b","tw_capture.py":"c"}
        self.keys = [f"warmup-{i:02}" for i in range(2)]+[f"request-{i:02}" for i in range(32)]

    def test_worker_replay_in_generation_statistics(self):
        rows=[(1,111,0,0),(1,7168,0,0),(1,7168,2,4),(0,0,31,62),
              (0,0,31,7228),(0,0,30,7225),(0,0,30,7226)]
        log="\n".join(line(i,*row) for i,row in enumerate(rows,1))
        hits,data=qa.timeline(log,dict(steps=6,context_rows=14336,warmup_context_rows=111))
        self.assertEqual(hits,[7172,7228,7226])
        self.assertEqual(data["generation_replays"],[(5,31,7228),(7,30,7226)])
        self.assertEqual(data["bypassed_steps"],0)
        trace(self.root,self.pins,hits[:1])
        with self.assertRaises((ValueError,RuntimeError)):
            qa.inspect_workers(self.root,self.pins,hits,"verify")

    def test_timeline(self):
        events=[(1,111,0,0),(0,0,1,1),(1,224,0,0),(0,0,1,2),
                (2,6144,0,0),(1,7168,8,16),(1,7168,2,3),(1,4096,2,4),
                (2,7680,8,16),(0,0,11,21)]
        stats=dict(steps=6,context_rows=32256,warmup_context_rows=335)
        log="\n".join(line(i,*row) for i,row in enumerate(events,14))
        hits,data=qa.timeline(log,stats)
        self.assertEqual(hits,[7184,7696])
        self.assertEqual((data["mixed_steps"],data["bypassed_steps"]),(4,2))
        with self.assertRaises(ValueError):
            qa.timeline(log.replace("Iteration(17)","Iteration(16)"),stats)
        with self.assertRaises(ValueError):
            qa.timeline(log,dict(stats,context_rows=1))

    def test_coverage(self):
        hits=[7184,7184,7200]
        for verify in (True,False):
            trace(self.root,self.pins,hits,verify)
            mode="verify" if verify else "measure"
            out=qa.inspect_workers(self.root,self.pins,hits,mode)
            self.assertEqual(out["observed_layers_per_rank"],63*(3 if verify else 1))
            self.assertEqual(out["same_input_boundary_checks"],4*189*3 if verify else 0)
            self.assertEqual(out["first_hit_only"],not verify)

    def test_reject_worker(self):
        for changed in ({"failed":[0]},{"checks":188},{"calls":62},{"n":7183},{"k":0},{"step":0}):
            trace(self.root,self.pins,[7184])
            target=self.root/"q38_weave/rank-3.jsonl"
            a,b=target.read_text().splitlines()
            target.write_text(a+"\n"+json.dumps(dict(json.loads(b),**changed))+"\n")
            with self.assertRaises(ValueError):
                qa.inspect_workers(self.root,self.pins,[7184],"verify")
        trace(self.root,self.pins,[7184])
        with self.assertRaises(ValueError):
            qa.inspect_workers(self.root,self.pins,[7184,7184],"verify")
        with self.assertRaises(ValueError):
            qa.inspect_workers(self.root,dict(self.pins,**{"tw_live.py":"x"}),[7184],"verify")

    def test_free_order(self):
        a=[dict(request_sha256=str(i),output_token_ids=[11]*512) for i in range(34)]
        b=[dict(x,output_token_ids=x["output_token_ids"][:]) for x in a]
        b[0]["output_token_ids"][-1]=3
        b[9]["output_token_ids"][1]=3
        out=qa.compare_streams(self.keys,a,b)
        self.assertEqual((out["exact_streams"],out["measured_exact"]),(32,31))
        self.assertEqual([x["first_difference"] for x in out["first_differences"]],[512,2])
        b[-1]["request_sha256"]="other"
        with self.assertRaises(ValueError):
            qa.compare_streams(self.keys,a,b)

    def test_evidence(self):
        owner=self.root/"owner"
        owner.mkdir()
        (owner/"exit_code").write_text("0")
        one=qa.digest(owner/"exit_code")+"  ./exit_code\n"
        (owner/"SHA256SUMS").write_text(one)
        qa.closed(owner)
        listing=self.root/"manifest"
        listing.write_text(one+qa.digest(owner/"SHA256SUMS")+"  ./SHA256SUMS\n")
        qa.check_list(owner,listing,full=True)
        (owner/"extra").write_text("unexpected")
        with self.assertRaises(ValueError):
            qa.check_list(owner,listing,full=True)
        (owner/"exit_code").write_text("1")
        with self.assertRaises(ValueError):
            qa.closed(owner)

    def test_metric_direction(self):
        a=dict(output_tok_s=100,ttft_ms=100,tpot_ms=10,e2e_ms=500)
        b=dict(output_tok_s=130,ttft_ms=110,tpot_ms=9,e2e_ms=500)
        out=qa.changes(a,b)
        for key,pct in zip(a,(30,-10,10,0)):
            self.assertAlmostEqual(out[key]["improvement_pct"],pct)

    def test_spec(self):
        a,b = [ql.plugin(mode)["plugins"][0] for mode in ("verify","measure")]
        self.assertEqual(a["files"],b["files"])
        self.assertEqual(dict(a["env"],Q38_WEAVE_MODE="measure"),b["env"])

    def test_full_native_capacity_contract(self):
        # Exercise the actual capacity parser and client timing, with a stub only
        # at the external transport's exact_request/peak_inflight boundary.
        import importlib.util
        file=ql.HERE.parents[2]/"sparse-prefix-ascend/tools/capacity_q64.py"
        spec=importlib.util.spec_from_file_location("capacity",file)
        cap=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cap)
        root=self.root
        rows=[]
        for _ in range(2):
            rows.extend([(1,8000,0,0)]*8+[(1,1536,0,0),(0,0,1,2)])
        rows.extend([(1,8000,0,0)]+[(1,8000,10,20)]*261+[(1,1152,8,16),(0,0,8,16)])
        log="FULL_DECODE_ONLY graph capture\n"+"\n".join(line(i,*r) for i,r in enumerate(rows))
        (root/"server.stdout").write_text(log)
        (root/"server.stderr").write_text("")
        folder=root/"client"
        folder.mkdir()
        begin=10**9
        samples = []
        for phase,t in (("before",1),("during",begin*100),("after",begin*266)):
            samples.append(dict(ns=t,phase=phase,values={"num_preemptions_total":0}))
        (root/"capacity.jsonl").write_text("\n".join(map(json.dumps,samples)))
        summaries = []
        for i,key in enumerate(self.keys):
            path=folder/key
            path.mkdir()
            (path/"response.sse").write_bytes(b"synthetic")
            (path/"receipt.json").write_text(json.dumps(dict(error=None,http_status=200,key=key,
                request_sha256=str(i),response_id=str(i),finish_reasons=["length"],
                output_token_ids=[1]*512,sse_sha256=qa.digest(path/"response.sse"),
                usage=[dict(prompt_tokens=65536,completion_tokens=512,
                            prompt_tokens_details=dict(cached_tokens=0))])))
            summaries.append(dict(response_id=str(i),ok=True,submit_ns=3*i if i<2 else begin+i,
                                  done_ns=3*i+1 if i<2 else begin*265,ttft_ns=219,tpot_ns=11))
        packet=dict(arm="candidate",diagnostic_only=True,error=None,concurrency=32,
                    release_ns=begin,warmups=summaries[:2],measured=summaries[2:])
        (folder/"CLIENT_RESULT.json").write_text(json.dumps(packet))
        h=SimpleNamespace(KEYS=self.keys,ALIAS="x")
        v=SimpleNamespace(exact_request=lambda *args:args[-1],peak_inflight=lambda _:32)
        out,_,hits=qa.client(h,cap,v,root,[0]*34,"candidate")
        self.assertEqual(len(hits),261)
        self.assertEqual(out["geometry"]["peak_generation_requests"],10)
        self.assertIsNone(out["pressure"]["recomputed_metric"])
        self.assertEqual(out["geometry"]["context_rows"],2097152)
        (folder/self.keys[2]/"response.sse").write_bytes(b"drift")
        with self.assertRaises(ValueError):
            qa.client(h,cap,v,root,[0]*34,"candidate")


if __name__=="__main__":
    unittest.main()
