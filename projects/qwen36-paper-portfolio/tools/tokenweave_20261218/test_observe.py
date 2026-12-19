"""Synthetic tests only. No NPU, vLLM, network or platform credentials."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import audit_observe as audit
import obs_entry as entry
import q64_live as q64
from tw_observe import describe, digest


def fixture(length):
    cases = {}
    frames = []
    first = describe([0],[],[[7,-1]],100)[0]
    pair = describe([1],[7],[[7,7]],100)[0]
    for i in range(34):
        start = 16128 if i>0 and length==32768 else 0
        cases[i]=dict(cached=start,ids=[7]*512,widths=[1]+[2]*255+[1],
                      submit=i,first=i+40,request=i)
        while start<length:
            n = min(length-start,7168)
            frames.append(dict(rows=[[i,start,n,0]],results=[first]))
            start += n
        for offset in range(0,512,2):
            frames.append(dict(rows=[[i,length+offset,2,1]],results=[pair]))
    # Place the first prefill chunk of request 1 next to request 0's first draft.
    j = next(i for i,f in enumerate(frames) if f["rows"][0][0]==3)
    chunk = frames.pop(j)
    frames[j-256]["rows"].extend(chunk["rows"])
    frames[j-256]["results"].extend(chunk["results"])
    geometry = [audit.geometry(f["rows"],length) for f in frames]
    return frames,cases,geometry


class Observe(unittest.TestCase):
    def test_paired_sites(self):
        src = entry.HERE/"mp_run.py"
        if not src.is_file():
            src = entry.HERE.parent/"mixed_q38_20261218"/"mp_run.py"
        mp = q64.load(src,q64.MP)
        mp.HERE = entry.HERE
        h = SimpleNamespace(sha=q64.digest,check=q64.check,BASE="base",EXEC=entry.HERE)
        h.command = lambda *a: ["--port","1"]
        for role in ("Aobs","Bobs"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)/role
                root.mkdir()
                scope = root.parent
                (scope/"window.json").write_text("{}")
                ctx = SimpleNamespace(h=h,mp=mp,length=32768,original=[],pins={},env_sha="env",
                                      baseline="old",scope=scope)
                plan,files = entry.expected(ctx,root,role,1)
                env,pins = mp.stage(h,root,plan["spec"])
                q64.check_site(root,files)
                self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
                self.assertEqual("Q38_WEAVE_MODE" in env,role=="Bobs")
                self.assertNotIn("ordered_ms",plan["spec"])
                self.assertTrue(plan["simultaneous"])
                self.assertFalse(plan["formal_comparison"])
                self.assertEqual(env["Q38_OBSERVE_LENGTH"],"32768")
        self.assertEqual(entry.spec("Bobs",65536)["plugins"][0]["env"]["Q38_OBSERVE_LENGTH"],"65536")

    def test_proposal_and_padding(self):
        rows = describe([0,1,1],[6,7],[[3,-1],[6,9],[8,-1]],100)
        self.assertEqual([x[:2] for x in rows],[[1,None],[2,True],[1,False]])
        self.assertEqual(rows[1][-1],digest([6]))
        self.assertEqual(rows[2][2],digest([8]))
        for output in ([[6,-1]],[[9,9]],[[-1,4]]):
            with self.assertRaises(ValueError):
                describe([1],[6],output,100)

    def test_both_lengths_full_suffix(self):
        for length in (32768,65536):
            frames,cases,geometry = fixture(length)
            events,hits,steps,count = audit.bind(frames,cases,length,geometry)
            self.assertEqual(hits,[7170])
            self.assertEqual(count["matched_http_tokens"],17408)
            self.assertEqual(count["accepted"],8192)
            self.assertEqual(count["clipped_final_bonus"],32)
            self.assertEqual(events[2][0].role,"prefill")
            self.assertEqual(events[2][1].role,"accepted")
            self.assertEqual(events[2][2].role,"bonus")
            self.assertTrue(events[2][2].mixed)
            self.assertEqual(events[2][511].start,length+510)
            geometry[-1] = (1,1,1,1)
            with self.assertRaises(ValueError):
                audit.bind(frames,cases,length,geometry)

    def test_sampler_drift_and_missing_step(self):
        frames,cases,geometry = fixture(32768)
        cases[1]["ids"][0] += 1
        with self.assertRaises(ValueError):
            audit.bind(frames,cases,32768,geometry)
        cases[1]["ids"][0] -= 1
        frames[1]["rows"][0][1] += 1
        with self.assertRaises(ValueError):
            audit.bind(frames,cases,32768,geometry)
        with self.assertRaises(ValueError):
            audit.bind(frames[1:],cases,32768,geometry)

    def test_tp4_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(4):
                head = dict(rank=rank,logical=rank,physical=rank+2,length=65536,pid=rank+1,source="abc")
                row = dict(step=1,rank=rank,rows=[[0,0,1,0]],results=[] if not rank else None)
                path = root/f"sample-{rank}.jsonl"
                path.write_text(json.dumps(head)+"\n"+json.dumps(row)+"\n")
            self.assertEqual(audit.trace(root,65536,"abc")[1],[1,2,3,4])
            row["rows"][0][1]=1
            path.write_text(json.dumps(head)+"\n"+json.dumps(row)+"\n")
            with self.assertRaises(ValueError):
                audit.trace(root,65536,"abc")

    def test_compare_on_common_prefix(self):
        frames,cases,geometry = fixture(65536)
        events,_,steps,_ = audit.bind(frames,cases,65536,geometry)
        def run(pid):
            return dict(pid=pid,release=pid,summary=dict(sse_set_sha256=str(pid)),steps=steps,
                        rows=[dict(x,ids=x["ids"][:]) for x in cases.values()],
                        events=[v[:] for v in events.values()],layout=[f["rows"] for f in frames])
        a,b = run(1),run(2)
        b["rows"][2]["ids"][183] = 9
        b["events"][2][183] = b["events"][2][183]._replace(role="rejected",accepted=False,slot=1)
        result = audit.comparison(a,b,True)
        self.assertEqual(result["measured_exact"],31)
        self.assertEqual(result["acceptance_relation"]["at"],1)
        self.assertEqual(result["first_difference_mod24"],{16:1})
        self.assertEqual(result["first_difference_roles"],{"accepted->rejected":1})
        self.assertEqual(result["differences"]["request-00"]["slots"],[0,1])


if __name__=="__main__":
    unittest.main()
