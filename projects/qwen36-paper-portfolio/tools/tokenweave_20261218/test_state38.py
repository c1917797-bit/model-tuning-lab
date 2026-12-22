"""CPU contract tests for the Q64 whole-sampler observer and comparison."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import q64free27 as z
import state38 as s
import test_first22_probe as original
import test_observe as observed
import test_q64free27 as free

token = z.OBS.token_hash
parent = z.render(z.p.blob(z.HERE/"tw_observe.py"), token([15]))
source = s.render(parent)
pin = sha256(source).hexdigest()


class Sampler(unittest.TestCase):
    def test_pre_sampler_hashes_and_real_call_count(self):
        # Original fixture runs the sampler once per call, overwrites logits
        # and verifies that the state slot resets. No extra sample is allowed.
        render = z.render
        with patch.object(z, "render", lambda *args: s.render(render(*args))):
            rows = free.Observer().exercise()
            other = free.Observer().exercise(2)
        self.assertIsNone(rows[0]["state38"])
        self.assertNotIn("state38",other[0])
        self.assertIsNone(rows[-1]["trace27"])
        self.assertEqual(len(rows[-1]["state38"]["points"]),1)
        for f in rows[1:5]:
            _,draft,all_rows = f["state38"]["points"][0]
            self.assertEqual(draft, f["results"][0][4])
            for j,old in enumerate(f["trace27"]["scores"]):
                self.assertEqual(all_rows[j], [old["flat"],old["hidden"]["sha256"],
                                               old["logits"]["sha256"], True])
        # Rejected draft still has a scored but uncommitted second row.
        self.assertEqual(len(rows[3]["trace27"]["scores"]),1)
        self.assertEqual(len(rows[3]["state38"]["points"][0][2]),2)

    def test_mixed_invalid_slot_and_signed_zero(self):
        m = ModuleType("test_worker")
        exec(source, m.__dict__)
        length = s.LENGTH
        keys = [token([i]*length) for i in range(3)]
        rows = [[keys[0],0,7168,0],[keys[1],length-2,2,0],[keys[2],length,2,1]]
        b = NS(num_prompt_tokens=[length]*3, num_tokens_no_spec=[length,length,length+1],
               token_ids_cpu=[None,[1]*length,[2]*length+[4,5]])
        r = NS(input_batch=b)
        meta = NS(target_logits_indices=torch.tensor([2]),bonus_logits_indices=torch.tensor([0,1,3]))
        h = torch.zeros((4,5120),dtype=torch.bfloat16)
        y = torch.zeros((4,8),dtype=torch.bfloat16)
        h[0,0] = y[0,1] = float("nan")
        y[2,0] = -0.0
        y[1,2] = float("-inf")
        marker = m._state26.set(h)
        try:
            a = m._snapshot38(r,rows,y,meta)["points"]
            self.assertIsNone(a[0])
            self.assertEqual(a[1][2][0][0],1)
            self.assertEqual(a[2][:2],[token([4]),token([5])])
            self.assertEqual([row[0] for row in a[2][2]], [2,3])
            self.assertNotEqual(a[2][2][0][2], a[2][2][1][2])
            self.assertTrue(all(j[3] for p in a if p for j in p[2]))
            y[3,0] = float("nan")
            self.assertFalse(m._snapshot38(r,rows,y,meta)["points"][2][2][1][3])
            meta.target_logits_indices = torch.tensor([1])
            with self.assertRaises(RuntimeError):
                m._snapshot38(r,rows,y,meta)
        finally:
            m._state26.reset(marker)

    def test_observer_drift(self):
        for other in (parent+b" ",source,parent.replace(b"_LIMIT27=48",b"_LIMIT27=38")):
            with self.assertRaises(ValueError):
                s.render(other)


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = root = Path(tmp.name)/"seal"/"Aobs"
        for folder in ("site","q38_observe","q38_first22"):
            (root/folder).mkdir(parents=True)
        plan = root/"ENTRY_PLAN.json"
        plan.write_text(json.dumps(dict(plugin_hashes={"tw_observe.py":pin})))
        (root/"site"/"tw_observe.py").write_bytes(source)
        original.Audit.setUpClass()
        arm = deepcopy(original.Audit.arm)
        arm.update(release=10, pid=300)
        frames = observed.fixture(s.LENGTH)[0]
        headers = [dict(rank=r,logical=r,physical=r+2,length=s.LENGTH,
                        source=pin,pid=200+r) for r in range(4)]
        initial = root/"q38_first22/rank-0.jsonl"
        initial.write_text("\n".join(map(json.dumps,[
            dict(headers[0],schema=s.first.SCHEMA,runner=s.first.RUNNER),*original.Audit.items])))
        prefix = [token([7]*i) for i in range(512)]
        pins = {}
        for rank, head in enumerate(headers):
            path = root/f"q38_observe/sample-{rank}.jsonl"
            with path.open("x", encoding="utf-8") as f:
                print(json.dumps(head), file=f)
                for step,(frame,rows) in enumerate(zip(frames,arm["layout"]),1):
                    payload = dict(step=step,rank=rank,rows=rows,trace27=None,
                                   results=None if rank else frame["results"])
                    if rank == 0:
                        flat = 0
                        points = []
                        for k,(_,start,q,n) in enumerate(rows):
                            pos = max(0,start+1-s.LENGTH)
                            scores = [[flat+j, "a"*64,"b"*64,True] for j in range(1+n)]
                            points.append(None if start+q<s.LENGTH else
                                          [prefix[pos],frame["results"][k][4],scores])
                            flat += 1+n
                        payload["state38"] = (dict(width=12345,dtype="torch.float32",points=points)
                                              if any(points) else None)
                    print(json.dumps(payload), file=f)
            pins[path.name] = s.obs.digest(path)
        arm["summary"] = dict(owner="seal",plan_sha256=s.obs.digest(plan),trace_sha256=pins,
                              sse_set_sha256="set",first_trace_sha256=s.obs.digest(initial))
        cls.a = s.audit(root,arm)
        cls.b = deepcopy(cls.a)
        cls.b["arm"].update(release=20,pid=400)
        cls.b["arm"]["summary"].update(sse_set_sha256="setB",owner="other")
        cls.b["summary"]["owner"] = "other"

    def test_all_positions_and_clipped_bonus(self):
        summary = self.a["summary"]
        self.assertEqual([summary[k] for k in ("committed","warmup","measured")],[17408,1024,16384])
        self.assertEqual(summary["clipped_bonus"],34)
        self.assertGreater(summary["inactive_slots"],0)
        pair = s.compare(self.a,self.b)
        self.assertTrue(pair["ordered_exact"])
        self.assertEqual(pair["comparable_committed"],17408)
        self.assertIsNone(pair["first_difference"])
        with self.assertRaises(ValueError):
            s.compare(self.a,self.a)

    def test_hidden_and_late_logit_difference(self):
        name = "request-20"
        values = self.b["committed"][name].copy()
        values[505] = ("c"*64,"d"*64)
        candidate = dict(self.b,committed=dict(self.b["committed"],**{name:values}))
        pair = s.compare(self.a,candidate)
        self.assertFalse(pair["ordered_exact"])
        self.assertFalse(pair["committed_exact"])
        self.assertTrue(pair["bonus_exact"])
        self.assertEqual(pair["per_request_first"][name],{"hidden":506,"logits":506})
        self.assertTrue(pair["first_difference"]["matched_batch_inputs"])
        self.assertNotIn("d"*64,json.dumps(pair,allow_nan=False))

    def test_unused_score_only(self):
        name = "warmup-00"
        old = self.b["extras"][name][512]
        extra = {512:(old[0],"f"*64,*old[2:])}
        candidate = dict(self.b,extras=dict(self.b["extras"],**{name:extra}))
        pair = s.compare(self.a,candidate)
        self.assertFalse(pair["ordered_exact"])
        self.assertTrue(pair["committed_exact"])
        self.assertFalse(pair["bonus_exact"])
        self.assertEqual(pair["first_difference"]["position"],512)

    def test_wrong_placement_and_earlier_context(self):
        arm = self.b["arm"]
        layout = list(arm["layout"])
        layout[1] = layout[0]
        new = dict(self.b,arm=dict(arm,layout=layout))
        pair = s.compare(self.a,new)
        self.assertFalse(pair["ordered_exact"])
        self.assertTrue(pair["committed_exact"])
        self.assertEqual(pair["first_difference"],dict(step=2,fields=["layout"],matched_batch_inputs=False))

    def test_missing_and_invalid_records(self):
        arm = self.a["arm"]
        frames,records,sha = s._open(self.root,arm)
        inactive = frames[0]
        active = next(x for x in frames if x["state38"])
        slot = active["state38"]["points"][0]
        for container,key,bad in ((inactive,"state38",{}),(slot,0,token([0])),
                                  (slot[2][0],3,False),(slot[2][0],0,1),
                                  (slot[2][0],1,"b"*64),(slot,2,[])):
            old = container[key]
            container[key] = bad
            with self.assertRaises(ValueError):
                s._scores(frames,records,arm,sha)
            container[key] = old
        with self.assertRaises(ValueError):
            s.audit(self.root,dict(arm,summary=dict(arm["summary"],trace_sha256={})))


if __name__ == "__main__":
    unittest.main()
