"""Synthetic diagnostics, without importing the serving stack."""
import json
from pathlib import Path
import tempfile
import unittest

import free_compare as fc


def fake_run(index):
    rows = [dict(request=str(i),response=str(i),submit=i,first=i+50,
                 cached=16128,ids=[i]*512,widths=[1]*512) for i in range(34)]
    return dict(rows=rows,ident=(32768,),steps=[(1,8064,0,0)],release=index,pid=(100,index),
                baseline="owner0",info=dict(owner=f"owner{index}",sse_set_sha256=str(index)))


class FreeCompare(unittest.TestCase):
    def setUp(self):
        self.runs = [fake_run(i) for i in range(3)]
        self.a,self.a2,self.b = [run["rows"][2:] for run in self.runs]

    def test_shared_prefix_and_warm_separation(self):
        self.runs[1]["rows"][1]["ids"][0] += 1
        self.a2[0]["ids"][11] = 90
        self.b[0]["ids"][10] = 91
        self.a[1]["ids"][511] = 92
        self.a2[2]["ids"][0] = 93
        self.a[3]["ids"][1] = 94
        self.a2[3]["ids"][1] = 95
        self.b[4]["ids"][0] = 96
        report = fc.compare(*self.runs,details=True)
        self.assertEqual(report["measured_sequence"],dict(
            all_equal=27,all_distinct=2,A1_differs=1,A2_differs=1,B_differs=1))
        self.assertEqual(report["earliest_token_on_common_prefix"],dict(
            all_equal=27,all_distinct=1,A1_differs=1,A2_differs=1,B_differs=2))
        self.assertEqual(report["requests"]["request-01"]["first_difference"],512)
        self.assertEqual(report["pairs"]["A1_A2"]["warm_exact"],1)
        self.assertEqual(report["pairs"]["A1_B"]["first_token_differences"],1)
        self.assertTrue(report["native_AA_varies"])
        self.assertTrue(all(report[k] is False for k in ("causal_attribution",
            "draft_acceptance_observed","same_schedule_certified","worker_slots_observed")))
        self.assertNotIn("ids",json.dumps(report))

    def test_width_position_and_tails(self):
        for i in range(4):
            self.b[i]["ids"][3] += 1
        for i,j in [(0,2),(1,3),(2,4),(4,510)]:
            self.b[i]["widths"][j:j+2] = [2]
        self.runs[2]["steps"].append((0,0,1,1))
        report = fc.compare(*self.runs)
        pair = report["pairs"]["A1_B"]
        self.assertEqual(pair["packet_relation"],dict(exact_equal_widths=27,
                         width_change_at=1,width_change_before=1,width_change_after=1,
                         equal_widths=1,exact_width_change=1))
        self.assertEqual(pair["packets_at_first_difference"],{
            "single->pair_end":1,"single->pair_start":1,"single->single":2})
        self.assertEqual(pair["first_geometry_difference"],2)
        self.assertFalse(report["native_AA_varies"])
        self.assertNotIn("requests",report)

    def test_http_positions_are_key_aligned(self):
        for row in self.a2:
            row["first"] = 200-row["first"]
        self.a2[0]["ids"][31] += 1
        self.a[1]["ids"][31] += 1
        self.b[2]["ids"][31] += 1
        report = fc.compare(*self.runs)
        movement = report["pairs"]["A1_A2"]["first"]
        self.assertEqual(movement["inversions"],496)
        self.assertEqual(movement["by_abs_rank_shift"]["16-31"],dict(total=16,diverged=2))
        self.assertEqual(report["where_natives_disagree_first_B_matches_by_HTTP_rank"],
                         dict(nearer=1,farther=1))
        self.assertEqual(report["pairs"]["A1_B"]["first"]["by_abs_rank_shift"],
                         {"0":dict(total=32,diverged=2)})

    def test_reject_drift(self):
        for key,bad in (("request","bad"),("cached",0),("response","3"),("submit",3),("first",53)):
            with self.subTest(key=key):
                runs = [fake_run(i) for i in range(3)]
                runs[1]["rows"][2][key]=bad
                with self.assertRaises(ValueError):
                    fc.compare(*runs)
        with self.assertRaises(ValueError):
            fc.compare(self.runs[0],self.runs[0],self.runs[2])
        self.runs[2]["baseline"]="other"
        with self.assertRaises(ValueError):
            fc.compare(*self.runs)

    def test_native_frozen_variants_and_reject_ordered(self):
        for length,(prompt,_,_) in fc.INPUTS.items():
            argv = ["--max-model-len",str(length+512),"--enable-prefix-caching","--no-async-scheduling",
                    "--max-num-seqs","32","--max-num-batched-tokens","8064","--port","1",
                    "--tensor-parallel-size","4","--dtype","bfloat16","--gpu-memory-utilization","0.94",
                    "--speculative-config",json.dumps(dict(method="qwen3_5_mtp",num_speculative_tokens=1)),
                    "--compilation-config",json.dumps(dict(mode=3,cudagraph_mode="FULL_DECODE_ONLY",
                                                            pass_config=dict(enable_sp=False)))]
            plan = dict(arm="A",plugins=fc.BASE,plugin_sha=None,argv=argv,simultaneous=True,port=1,
                        formal_comparison=False,pins=dict(prompts=prompt),base_env_sha="test")
            with tempfile.TemporaryDirectory() as d:
                self.assertEqual(fc.identity(Path(d),plan,False)[0],length)
                plan["simultaneous"]=False
                with self.assertRaises(ValueError):
                    fc.identity(Path(d),plan,False)

    def test_wire_and_receipt(self):
        for length,(_,_,cached) in fc.INPUTS.items():
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)/"request-00"
                folder.mkdir()
                (folder/"request.json").write_bytes(b"synthetic")
                chunks = [[2]]+[[3,4]]*255+[[5]]
                events = [dict(id="r",choices=[dict(index=0,token_ids=c)]) for c in chunks]
                events[-1]["choices"][0]["finish_reason"]="length"
                events.append(dict(id="r",choices=[],usage=dict(prompt_tokens=length,completion_tokens=512,
                              prompt_tokens_details=dict(cached_tokens=cached))))
                sse = "".join("data: "+json.dumps(e)+"\n\n" for e in events).encode()+b"data: [DONE]\n"
                (folder/"response.sse").write_bytes(sse)
                record = dict(key=folder.name,request_sha256=fc.sha(b"synthetic"),sse_sha256=fc.sha(sse),
                             response_id="r",http_status=200,error=None,events=[
                             dict(token_ids=c,received_ns=i+1) for i,c in enumerate(chunks)],
                             output_token_ids=sum(chunks,[]),submit_ns=0,done_ns=300)
                (folder/"receipt.json").write_text(json.dumps(record))
                parsed = fc.case(folder,dict(ok=True),length,True)
                self.assertEqual(parsed["widths"],[1]+[2]*255+[1])
                (folder/"response.sse").write_bytes(sse[:-10])
                with self.assertRaises(ValueError):
                    fc.case(folder,dict(ok=True),length,True)


if __name__=="__main__":
    unittest.main()
